"""Real-data pipeline (IEEE-CIS). Writes everything to results/ieee/ and models/ieee/.

    python -m fraudlab.ieee.pipeline
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import data, evaluate, model, rules, signals
from . import adversarial, backtest, cases, graph, history

TARGET = "isFraud"
DELAY_DAYS = 30
SIGNALS = signals.SIGNAL_COLUMNS
HIST = history.HISTORY_COLUMNS
GRAPH = graph.GRAPH_COLUMNS
CHEAP_SIGNALS = ["card_txn_1h", "card_txn_24h", "card_small_24h", "amt_ratio", "hour_of_day"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ feature building
def choose_cap(df: pd.DataFrame, train_mask: np.ndarray, caps=(5, 10, 30)) -> tuple[int, pd.DataFrame]:
    """Pick the graph link cap on the TRAIN period only (lift of 'linked to known fraud',
    requiring >= 0.5% support)."""
    best, best_lift, rows, frames = caps[0], -1.0, [], {}
    y = df.loc[train_mask, TARGET]
    for cap in caps:
        g = graph.graph_features(df, cap=cap)
        frames[cap] = g
        gt = df.loc[train_mask, ["TransactionID"]].merge(g, on="TransactionID", how="left")
        m = (gt["comp_known_fraud"] >= 1).to_numpy()
        lift = y.to_numpy()[m].mean() / y.mean() if m.mean() >= 0.005 else 0.0
        rows.append({"cap": cap, "support": float(m.mean()), "lift_train": float(lift),
                     "recall_train": float(y.to_numpy()[m].sum() / y.sum())})
        if lift > best_lift:
            best, best_lift = cap, lift
    return best, frames[best], pd.DataFrame(rows)


def build(df: pd.DataFrame, train_mask_fn) -> tuple[pd.DataFrame, dict]:
    info = {}
    df = signals.compute_signals(df)
    df = history.add_history(df, DELAY_DAYS)
    naive = history.history_features(df, 0).rename(columns={c: c + "_naive" for c in HIST})
    df = df.merge(naive, on="TransactionID", how="left")
    cap, g, cap_table = choose_cap(df, train_mask_fn(df))
    info["graph_cap"] = cap
    info["graph_cap_selection"] = cap_table.to_dict(orient="records")
    df = df.merge(g, on="TransactionID", how="left")
    return df, info


def hypotheses(train: pd.DataFrame) -> pd.DataFrame:
    c = {
        "card used >=3x in last hour": train["card_txn_1h"] >= 3,
        "card used >=5x in last 24h": train["card_txn_24h"] >= 5,
        ">=1 small (<$5) payment in 24h": train["card_small_24h"] >= 1,
        "amount >= 3x card average": train["amt_ratio"] >= 3,
        "new device on established card": train["device_new_for_card"] == 1,
        "device fingerprint with <=4 cards": train["device_distinct_cards"] <= 4,
        "device fingerprint with >=50 cards": train["device_distinct_cards"] >= 50,
        "card has confirmed fraud (30d delay)": train["card_known_fraud"] >= 1,
        "device has confirmed fraud (30d delay)": train["device_known_fraud"] >= 1,
        "linked to confirmed fraud (graph, 30d delay)": train["comp_known_fraud"] >= 1,
        "email domains differ": train["email_mismatch"] == 1,
        "first time card seen": train["card_first_seen"] == 1,
        "night hours (00-05)": train["hour_of_day"] <= 5,
    }
    t = evaluate.signal_table(train, TARGET, c)
    t["verdict"] = np.where(t["lift"] >= 1.5, "keep", np.where(t["lift"] >= 1.0, "weak", "reject"))
    return t


def fit_rules(train, val):
    th = rules.tune_all(train, train[TARGET])
    engine = rules.RuleEngine(rules.make_rules(th)).fit_weights(train, train[TARGET])
    disabled = engine.gate_on_validation(val, val[TARGET])
    return engine, th, disabled


# ------------------------------------------------------------------ main
def run(out: str = "results/ieee", raw: str = "data/raw", quick: bool = False, seed: int = 0) -> dict:
    out_dir = Path(out)
    (out_dir / "img").mkdir(parents=True, exist_ok=True)
    pq = Path("data/processed") / data.PARQUET
    if not pq.exists():
        log("building parquet")
        data.build_parquet(raw, pq.parent)
    keep = list(dict.fromkeys(
        ["TransactionID", "TransactionDT", TARGET, "id_33"] + signals.REQUIRED_INPUT
        + model.RAW_NUMERIC + model.RAW_CATEGORICAL
    ))
    df = data.load(pq, columns=keep)
    if quick:
        df = df.iloc[: len(df) // 4].copy()
    q55, q70 = df["TransactionDT"].quantile([0.55, 0.70])
    log(f"loaded {len(df):,} rows; building signals, delayed-label history and graph")
    df, info = build(df, lambda d: (d["TransactionDT"] <= q55).to_numpy())
    df["first_fraud_eval"] = history.first_fraud_mask(df)
    months = backtest.month_index(df)

    train = df[df["TransactionDT"] <= q55]
    val = df[(df["TransactionDT"] > q55) & (df["TransactionDT"] <= q70)]
    test = df[df["TransactionDT"] > q70]
    res: dict = {"rows": {"train": len(train), "val": len(val), "test": len(test)},
                 "base_rate_test": float(test[TARGET].mean()), **info}

    # A1. label structure
    res["label_structure"] = history.label_structure(df)

    # A2. label delay: naive vs delayed "known fraud" history (test period)
    ld = []
    for name, col in (("card", "card_known_fraud"), ("device", "device_known_fraud")):
        for setting, c in (("instant labels (leaky)", col + "_naive"), ("30-day delay (realistic)", col)):
            m = (test[c] >= 1).to_numpy()
            ld.append({"entity": name, "setting": setting, "support": float(m.mean()),
                       "precision": float(test[TARGET].to_numpy()[m].mean()) if m.sum() else float("nan"),
                       "recall": float(test[TARGET].to_numpy()[m].sum() / test[TARGET].sum())})
    pd.DataFrame(ld).to_csv(out_dir / "label_delay.csv", index=False)

    # hypotheses (train only)
    log("hypotheses and rules")
    hyp = hypotheses(train)
    hyp.to_csv(out_dir / "hypotheses.csv", index=False)

    # A4. rules: tune on train, gate on val, report on test (all and new-fraud only)
    engine, th, disabled = fit_rules(train, val)
    res["rule_thresholds"] = th
    res["rules_disabled_by_validation"] = disabled
    engine.report(test, test[TARGET]).to_csv(out_dir / "rules_test.csv", index=False)
    nf = test["first_fraud_eval"].to_numpy()
    engine.report(test[nf], test.loc[nf, TARGET]).to_csv(out_dir / "rules_test_new_fraud.csv", index=False)
    bt = backtest.monthly_rule_backtest(df, engine, months)
    bt.to_csv(out_dir / "rule_backtest_monthly.csv", index=False)
    drift_cols = ["TransactionAmt", "card_txn_24h", "amt_ratio", "device_distinct_cards", "C1", "C13", "D1",
                  "comp_known_fraud"]
    backtest.psi_table(df, drift_cols, months).to_csv(out_dir / "psi_drift.csv", index=False)

    # A5. models
    log("models")
    cat = [c for c in model.RAW_CATEGORICAL if c in df.columns]
    raw_num = [c for c in model.RAW_NUMERIC if c in df.columns]
    fsets = {
        "model: vendor features": raw_num,
        "model: + my SQL signals": raw_num + SIGNALS,
        "model: + signals + history + graph": raw_num + SIGNALS + HIST + GRAPH,
        "model: same, instant labels (leaky)": raw_num + SIGNALS + [c + "_naive" for c in HIST] + GRAPH,
    }
    scores, boosters = {}, {}
    rule_s = engine.score(test)
    scores["rules only (YAML)"] = rule_s
    for name, num in fsets.items():
        b, meta = model.train(train, val, TARGET, num=num, cat=cat, seed=seed)
        boosters[name] = (b, meta)
        scores[name] = model.predict(b, meta, test)
    iso_cols = raw_num + SIGNALS
    scores["isolation forest (no labels)"] = model.isolation_forest(train, test, iso_cols, seed)

    rows = []
    for name, s in scores.items():
        for subset, mask in (("all fraud", np.ones(len(test), bool)), ("new fraud only", nf)):
            m = evaluate.summarize(test[TARGET].to_numpy()[mask], np.asarray(s)[mask], fracs=(0.005, 0.01, 0.02))
            rows.append({"approach": name, "subset": subset, **m})
    cmp_ = pd.DataFrame(rows)
    cmp_.to_csv(out_dir / "comparison.csv", index=False)

    full_name = "model: + signals + history + graph"
    b_full, meta_full = boosters[full_name]
    model.importance(b_full, 20).to_csv(out_dir / "feature_importance.csv", index=False)

    # entity-level detection at a 1% review budget
    ent_rows = []
    for name in ("rules only (YAML)", "model: vendor features", full_name):
        flag = evaluate.top_k_mask(scores[name], 0.01)
        ent_rows.append({"approach": name, **evaluate.entity_detection(test, flag)})
    pd.DataFrame(ent_rows).to_csv(out_dir / "entity_detection.csv", index=False)

    # decision policy: thresholds from validation
    val_s = model.predict(b_full, meta_full, val)
    res["decision_policy"] = evaluate.decision_policy(val[TARGET], val_s, test, scores[full_name])

    # SHAP: global and per alert
    log("SHAP")
    samp = test.sample(min(20000, len(test)), random_state=seed)
    sv = model.shap_values(b_full, meta_full, samp)
    glob = sv.abs().mean().sort_values(ascending=False).head(20)
    glob.rename("mean_abs_shap").to_csv(out_dir / "shap_global.csv")
    top = test.assign(score=scores[full_name]).nlargest(25, "score")
    reasons = model.top_reasons(model.shap_values(b_full, meta_full, top), 3)
    alerts = top[["TransactionID", "TransactionAmt", "ProductCD", "card_txn_24h", "device_new_for_card",
                  "card_known_fraud", "comp_known_fraud", "score", TARGET]].copy()
    alerts["top_reasons"] = [", ".join(r) for r in reasons]
    alerts.to_csv(out_dir / "alerts_with_reasons.csv", index=False)

    # rolling out-of-time folds
    log("rolling folds")
    fold_rows = []
    for m in (3, 4, 5):
        tr_all = df[months < m]
        te = df[months == m]
        if len(te) < 1000 or tr_all[TARGET].sum() < 200:
            continue  # e.g. --quick subset does not reach this month
        cut = tr_all["TransactionDT"].quantile(0.85)
        tr, va = tr_all[tr_all["TransactionDT"] <= cut], tr_all[tr_all["TransactionDT"] > cut]
        eng, _, _ = fit_rules(tr, va)
        fold_scores = {"rules only (YAML)": eng.score(te)}
        for name in ("model: vendor features", full_name):
            b, meta = model.train(tr, va, TARGET, num=fsets[name], cat=cat, seed=seed)
            fold_scores[name] = model.predict(b, meta, te)
        for name, s in fold_scores.items():
            r = evaluate.at_review_capacity(te[TARGET], s, 0.01)
            fold_rows.append({"test_month": m, "approach": name, "precision@1%": r["precision"],
                              "recall@1%": r["recall"],
                              "pr_auc": evaluate.summarize(te[TARGET], s, fracs=(0.01,))["pr_auc"]})
    pd.DataFrame(fold_rows).to_csv(out_dir / "rolling_folds.csv", index=False)

    # A6. adversarial robustness
    log("adversarial")
    robust_num = [c for c in fsets[full_name] if c not in CHEAP_SIGNALS + ["TransactionAmt"]]
    b_rob, meta_rob = model.train(train, val, TARGET, num=robust_num, cat=cat, seed=seed)
    scorers = {
        "rules only (YAML)": engine.score,
        "model: vendor features": lambda d: model.predict(*boosters["model: vendor features"], d),
        "model: full": lambda d: model.predict(b_full, meta_full, d),
        "model: full minus cheap features": lambda d: model.predict(b_rob, meta_rob, d),
    }
    adversarial.robustness(test, scorers, 0.01, seed).to_csv(out_dir / "adversarial.csv", index=False)

    # A3. ring case studies (past data: train + validation, labels allowed for investigation)
    log("case studies")
    res["cases"] = cases.run_cases(df[df["TransactionDT"] <= q70], out_dir / "cases", k=3, cap=info["graph_cap"])

    # save model + rules for the API
    model.save(b_full, meta_full, "models/ieee")
    Path("models/ieee/rules.json").write_text(json.dumps({"thresholds": th, "weights": engine.weights()}))
    res["comparison_headline"] = (
        cmp_[cmp_["subset"] == "all fraud"].set_index("approach")[["pr_auc", "precision@1.0%", "recall@1.0%"]]
        .round(4).to_dict(orient="index")
    )
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2, default=float))
    from . import figures

    figures.make_all(out_dir)
    log("done")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/ieee")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    run(a.out, a.raw, a.quick)


if __name__ == "__main__":
    main()
