"""End-to-end run: data -> signals -> hypotheses -> rules -> model -> simulator -> report.

    python -m fraudlab.pipeline --raw data/raw --out results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, evaluate, model, rules, signals, simulator

TARGET = "isFraud"


def hypotheses(train: pd.DataFrame) -> pd.DataFrame:
    """One row per hypothesis: is the condition riskier than average, and how often does it fire?"""
    c = {
        "card used >=1x in last hour": train["card_txn_1h"] >= 1,
        "card used >=3x in last hour": train["card_txn_1h"] >= 3,
        "card used >=5x in last 24h": train["card_txn_24h"] >= 5,
        ">=1 small (<$5) payment in 24h": train["card_small_24h"] >= 1,
        ">=2 small (<$5) payments in 24h": train["card_small_24h"] >= 2,
        "amount >= 3x card average": train["amt_ratio"] >= 3,
        "new device on established card": train["device_new_for_card"] == 1,
        "device fingerprint with <=4 cards": train["device_distinct_cards"] <= 4,
        "device fingerprint with >=50 cards": train["device_distinct_cards"] >= 50,
        "email domains differ": train["email_mismatch"] == 1,
        "first time card seen": train["card_first_seen"] == 1,
        "night hours (00-05)": train["hour_of_day"].isin(rules.NIGHT_HOURS),
    }
    t = evaluate.signal_table(train, TARGET, c)
    t["verdict"] = np.where(t["lift"] >= 1.5, "keep", np.where(t["lift"] >= 1.0, "weak", "reject"))
    return t


def tune_thresholds(train: pd.DataFrame) -> dict:
    y = train[TARGET]
    return {
        "velocity_1h": rules.tune_threshold(train, y, "card_txn_1h", [1, 2, 3, 4, 5, 8]),
        "burst_24h": rules.tune_threshold(train, y, "card_txn_24h", [3, 5, 10, 20, 40]),
        "card_testing_small_24h": rules.tune_threshold(train, y, "card_small_24h", [1, 2, 3]),
        "amt_spike_ratio": rules.tune_threshold(train, y, "amt_ratio", [2, 3, 5, 10, 20]),
    }


def run(raw: str, out: str, review_frac: float = 0.01, quick: bool = False) -> dict:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pq = Path("data/processed") / data.PARQUET
    if not pq.exists():
        data.build_parquet(raw, pq.parent)
    df = data.load(pq)
    if quick:
        df = df.iloc[: len(df) // 5]
    df = signals.compute_signals(df)

    # time-ordered split: 55% train | 15% validation (early stopping) | 30% test
    q55, q70 = df["TransactionDT"].quantile([0.55, 0.70])
    train, val, test = (
        df[df["TransactionDT"] <= q55],
        df[(df["TransactionDT"] > q55) & (df["TransactionDT"] <= q70)],
        df[df["TransactionDT"] > q70],
    )
    res: dict = {
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "base_rate_test": float(test[TARGET].mean()),
    }

    # 1. hypotheses (train period only)
    hyp = hypotheses(train)
    hyp.to_csv(out_dir / "hypotheses.csv", index=False)

    # 2. rules
    th = tune_thresholds(train)  # thresholds + weights from the train period only
    engine = rules.RuleEngine(rules.make_rules(th)).fit_weights(train, train[TARGET])
    # Rules that stop beating the base rate on LATER (validation) data are switched off.
    res["rules_disabled_by_validation"] = engine.gate_on_validation(val, val[TARGET])
    engine.report(val, val[TARGET]).to_csv(out_dir / "rules_val.csv", index=False)
    rep = engine.report(test, test[TARGET])
    rep.to_csv(out_dir / "rules_test.csv", index=False)
    rule_score = engine.score(test)
    res["thresholds"] = th

    # 3. model with and without signals
    outs = {}
    for name, use in (("model_raw_only", False), ("model_raw_plus_signals", True)):
        booster, meta = model.train(train, val, TARGET, use_signals=use)
        outs[name] = (booster, meta, model.predict(booster, meta, test))
    imp = model.importance(outs["model_raw_plus_signals"][0])
    imp.to_csv(out_dir / "feature_importance.csv", index=False)
    booster, meta, _ = outs["model_raw_plus_signals"]
    model.save(booster, meta, "models")
    (Path("models") / "rules.json").write_text(
        json.dumps({"thresholds": th, "weights": {r.name: r.weight for r in engine.rules}})
    )

    # 4. comparison at fixed review capacity
    ms = outs["model_raw_plus_signals"][2]
    combo = (
        pd.Series(rule_score).rank(pct=True).to_numpy() * 0.3
        + pd.Series(ms).rank(pct=True).to_numpy() * 0.7
    )
    approaches = {
        "rules only": rule_score,
        "model (raw features)": outs["model_raw_only"][2],
        "model (raw + signals)": ms,
        "rules + model blend": combo,
    }
    rows = []
    for name, s in approaches.items():
        m = evaluate.summarize(test[TARGET], s, fracs=(0.005, 0.01, 0.05))
        m["approach"] = name
        rows.append(m)
    cmp_ = pd.DataFrame(rows).set_index("approach")
    cmp_.to_csv(out_dir / "comparison.csv")
    res["comparison"] = cmp_.round(4).to_dict(orient="index")

    # 5. simulator (synthetic)
    sim = simulator.run_rounds()
    sim.to_csv(out_dir / "simulator.csv", index=False)

    _plots(out_dir, cmp_, sim, hyp)
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2, default=float))
    return res


def _plots(out_dir: Path, cmp_: pd.DataFrame, sim: pd.DataFrame, hyp: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img = out_dir / "img"
    img.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    col = "precision@1.0%"
    cmp_[col].plot.barh(ax=ax, color="#3b6ea5")
    ax.set_xlabel("precision when analysts review the riskiest 1% of transactions")
    ax.set_ylabel("")
    ax.axvline(cmp_["base_rate"].iloc[0], color="gray", ls="--", lw=1)
    ax.text(cmp_["base_rate"].iloc[0], -0.45, " base rate", color="gray", fontsize=8)
    fig.tight_layout()
    fig.savefig(img / "precision_at_1pct.png", dpi=150)
    plt.close(fig)

    piv = sim.pivot(index="attacker", columns="detector", values="recall").loc[
        ["naive", "evasive", "rooted"]
    ]
    fig, ax = plt.subplots(figsize=(5.2, 3))
    im = ax.imshow(piv.to_numpy(), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(piv.shape[1]), piv.columns)
    ax.set_yticks(range(piv.shape[0]), piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.iloc[i, j]:.0%}", ha="center", va="center")
    ax.set_title("Recall by attacker adaptation (synthetic)")
    fig.tight_layout()
    fig.savefig(img / "simulator_recall.png", dpi=150)
    plt.close(fig)

    h = hyp.sort_values("lift")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(h["signal"], h["lift"], color=["#b5483a" if v < 1 else "#3b6ea5" for v in h["lift"]])
    ax.axvline(1, color="gray", ls="--", lw=1)
    ax.set_xlabel("lift vs. average fraud rate (train period)")
    fig.tight_layout()
    fig.savefig(img / "hypothesis_lift.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="use first 20%% of rows")
    a = ap.parse_args()
    res = run(a.raw, a.out, quick=a.quick)
    print(json.dumps(res["comparison"], indent=2))


if __name__ == "__main__":
    main()
