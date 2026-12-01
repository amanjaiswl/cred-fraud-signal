"""Rewards-farming pipeline (SYNTHETIC). Writes results/world/ and models/world/.

    python -m fraudlab.world.pipeline            # full: 50k users, ~10 s per world
    python -m fraudlab.world.pipeline --quick    # 10k users

Story it produces:
  1. Hypotheses: which per-user signals separate farmers from honest users (train period).
  2. Rules v1 (written against naive farmers) -> precision/recall per rule and per variant.
  3. The attacker adapts (level 1): same honest users, farmers change behaviour.
     v1 rules break; v2 rules (links between accounts) recover most of it.
  4. A model trained BEFORE the attacker adapted: per-account features vs + link/graph features.
  5. Decision policy: hold coins / step-up / allow, with good users affected per day.
  6. Louvain communities vs. true rings, attacker economics, SHAP reasons for alerts.

Users are split by signup time: train < day 35, validation 35-45, test >= 45. Every feature
is computed as of the end of each user's 21-day coin hold, from events up to that moment.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import evaluate, model, rules
from . import features, graph, simulate

RULES_PATH = rules.CONFIG_DIR / "rules_world.yaml"
TARGET = "is_farmer"
DAY = 86400
SPLIT_DAYS = (35, 45)
REVIEW_FRAC = 0.03  # analysts can review ~3% of users finishing their coin hold
PER_ACCOUNT = [c for c in features.FEATURES if c not in features.SHARED]
LINKED = features.FEATURES + graph.GRAPH_FEATURES
VARIANTS = ["device_farm", "cycling", "referral_ring", "redemption_dump"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ data
def build_world(cfg: dict, level: int) -> tuple[dict, pd.DataFrame]:
    t = simulate.simulate(cfg, level=level)
    f = features.user_features(t, cfg["observe_days"])
    f = graph.graph_features(t, f)
    day = f["signup_ts"] / DAY
    f["split"] = np.select([day < SPLIT_DAYS[0], day < SPLIT_DAYS[1]], ["train", "val"], "test")
    f["group"] = f["variant"].where(f[TARGET] == 1, f["segment"])
    return t, f


def hypotheses(train: pd.DataFrame) -> pd.DataFrame:
    """Each idea written down before looking at results; tested on the TRAIN period."""
    c = {
        "device shared by >= 4 accounts": train["accounts_per_device"] >= 4,
        "emulator seen": train["emulator"] == 1,
        "first coins within 6h of signup": train["first_earn_age_h"] <= 6,
        "bonuses >= 50% of coins earned": train["bonus_share"] >= 0.5,
        ">= 50% of bill money back via UPI in 48h": train["cycle_ratio_48h"] >= 0.5,
        ">= 50% back within 7 days": train["cycle_ratio_7d"] >= 0.5,
        "UPI payer shared with >= 3 accounts": train["counterparty_shared_users"] >= 3,
        "referred by a busy referrer (>= 3)": train["referrer_fanout"] >= 3,
        ">= 80% of redeemed coins on resellable vouchers": (train["resellable_share"] >= 0.8) & (train["redemptions"] > 0),
        "delivery address shared by >= 3 accounts": train["address_shared_users"] >= 3,
        "redeemed within 3 days of first earn": train["earn_to_redeem_h"] <= 72,
        ">= 4 cards used": train["cards_used"] >= 4,
        ">= 5 linked accounts signed up within 7 days": train["ring_score"] >= 5,
    }
    return evaluate.signal_table(train, TARGET, c)


def engine(max_version: int) -> rules.RuleEngine:
    return rules.RuleEngine(rules.make_rules(path=RULES_PATH, max_version=max_version))


def variant_recall(df: pd.DataFrame, flagged: np.ndarray) -> dict:
    out = {g: float(flagged[(df["group"] == g).to_numpy()].mean()) for g in VARIANTS + ["normal", "power"]}
    y = df[TARGET].to_numpy() == 1
    out["all_farmers"] = float(flagged[y].mean())
    out["precision"] = float(y[flagged].mean()) if flagged.any() else float("nan")
    out["alerts"] = int(flagged.sum())
    return out


def rule_report(df: pd.DataFrame, eng: rules.RuleEngine) -> pd.DataFrame:
    rep = eng.report(df, df[TARGET]).drop(columns=["attacker_cost", "weight"])
    fired = eng.fired(df)
    power = (df["group"] == "power").to_numpy()
    rep["power_users_flagged"] = rep["rule"].map(lambda r: float(fired[r].to_numpy()[power].mean()))
    return rep


# ------------------------------------------------------------------ money
def coin_impact(df: pd.DataFrame, flagged: np.ndarray, inr_per_coin: float) -> dict:
    """Coins on farmer accounts we hold at the end of the coin hold, and honest coins we hold."""
    y = df[TARGET].to_numpy() == 1
    coins = df["coins_earned"].to_numpy()
    return {
        "farm_coins_held_share": float(coins[y & flagged].sum() / max(1, coins[y].sum())),
        "farm_inr_held": float(coins[y & flagged].sum() * inr_per_coin),
        "honest_users_held": int((~y & flagged).sum()),
    }


def decision_policy(val: pd.DataFrame, val_s, test: pd.DataFrame, test_s, inr_per_coin: float,
                    hold_precision: float = 0.9) -> dict:
    """HOLD coins where validation precision >= 90%; STEP-UP (KYC / device check) for the next
    REVIEW_FRAC of users below that; ALLOW everything else. Thresholds come from validation only."""
    val_s = np.asarray(val_s, dtype=float)
    hold_thr = evaluate._threshold_at_precision(val[TARGET].to_numpy(), val_s, hold_precision)
    below = val_s[val_s < hold_thr]  # step-up = the next REVIEW_FRAC of users below the hold line
    step_thr = float(np.quantile(below, 1 - REVIEW_FRAC)) if len(below) else hold_thr
    y = test[TARGET].to_numpy() == 1
    days = (test["signup_ts"].max() - test["signup_ts"].min()) / DAY
    hold = test_s >= hold_thr
    step = (test_s >= step_thr) & ~hold
    out = {"hold_threshold": hold_thr, "step_up_threshold": step_thr, "test_days": days}
    for name, m in (("hold", hold), ("step_up", step), ("allow", ~(hold | step))):
        out[name] = {
            "users_per_day": float(m.sum() / days),
            "farmers": int((m & y).sum()),
            "honest_users": int((m & ~y).sum()),
            "honest_per_day": float((m & ~y).sum() / days),
            "power_users": int((m & (test["group"] == "power").to_numpy()).sum()),
            **coin_impact(test, m, inr_per_coin),
        }
    return out


def economics(worlds: dict, inr_per_coin: float) -> pd.DataFrame:
    """What adapting cost the attacker: coins, real money, devices and time per farm account."""
    rows = []
    for lvl, (t, f) in worlds.items():
        ud = t["user_devices"].merge(f[["user_id", "ring_id", "variant"]], on="user_id")
        ud = ud[ud["ring_id"] >= 0]
        dev = ud.groupby("variant")["device_id"].nunique() / ud.groupby("variant")["user_id"].nunique()
        for v, g in f[f[TARGET] == 1].groupby("variant"):
            rows.append({
                "attacker": lvl, "variant": v, "accounts": len(g),
                "coins_per_account": float(g["coins_earned"].median()),
                "inr_per_account": float(g["coins_earned"].median() * inr_per_coin),
                "bill_rupees_per_account": float(g["bill_amount"].median()),
                "devices_per_account": float(dev.get(v, np.nan)),
                "hours_to_first_redeem": float((g["first_earn_age_h"] + g["earn_to_redeem_h"]).median()),
            })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def run(out: str = "results/world", models_out: str = "models/world", quick: bool = False, seed: int = 0) -> dict:
    out_dir, img = Path(out), Path(out) / "img"
    img.mkdir(parents=True, exist_ok=True)
    cfg = simulate.load_config()
    if quick:
        cfg["n_users"] = 10000
    inr = cfg["coins"]["inr_per_coin"]
    summary: dict = {"config": cfg, "split_days": SPLIT_DAYS, "review_frac": REVIEW_FRAC}

    log("simulating naive (level 0) and adapted (level 1) worlds")
    t0, f0 = build_world(cfg, 0)
    t1, f1 = build_world(cfg, 1)
    summary["tables"] = {k: len(v) for k, v in t0.items()}
    summary["groups"] = f0["group"].value_counts().to_dict()
    tr0, va0, te0 = (f0[f0["split"] == s] for s in ("train", "val", "test"))
    tr1, va1, te1 = (f1[f1["split"] == s] for s in ("train", "val", "test"))
    summary["rows"] = {s: int((f0["split"] == s).sum()) for s in ("train", "val", "test")}
    summary["farmers_test"] = int(te0[TARGET].sum())

    log("hypotheses on the train period")
    hypotheses(tr0).to_csv(out_dir / "hypotheses.csv", index=False)

    log("rules v1 / v2 on naive and adapted test periods")
    rows, rep = [], []
    for world, te in (("naive", te0), ("adapted", te1)):
        for v in (1, 2):
            e = engine(v)
            flagged = e.fired(te).any(axis=1).to_numpy()
            rows.append({"attacker": world, "rules": f"v{v}", **variant_recall(te, flagged),
                         **coin_impact(te, flagged, inr)})
            if v == 2:
                rep.append(rule_report(te, e).assign(attacker=world))
    pd.DataFrame(rows).to_csv(out_dir / "rules_by_variant.csv", index=False)
    pd.concat(rep).to_csv(out_dir / "rules_test.csv", index=False)

    log("models trained before the attacker adapted")
    scores, cmp_rows, boosters = {}, [], {}
    for name, cols in (("model: per-account features", PER_ACCOUNT), ("model: + link & graph features", LINKED)):
        b, meta = model.train(tr0, va0, target=TARGET, num=cols, cat=[], seed=seed)
        boosters[name] = (b, meta)
        for world, te in (("naive", te0), ("adapted", te1)):
            scores[(name, world)] = model.predict(b, meta, te)
    b, meta = model.train(tr1, va1, target=TARGET, num=LINKED, cat=[], seed=seed)
    scores[("model: retrained on adapted labels", "adapted")] = model.predict(b, meta, te1)
    for world, te in (("naive", te0), ("adapted", te1)):
        scores[("isolation forest (no labels)", world)] = model.isolation_forest(tr0, te, LINKED, seed=seed)
        e = engine(2).fit_weights(tr0, tr0[TARGET], min_support=10)
        scores[("rules v2, weighted", world)] = e.score(te)
    for (name, world), s in scores.items():
        te = te0 if world == "naive" else te1
        m = evaluate.top_k_mask(s, REVIEW_FRAC)
        cmp_rows.append({"approach": name, "attacker": world, **evaluate.summarize(te[TARGET], s, (0.01, REVIEW_FRAC)),
                         **{f"recall_{g}": float(m[(te["group"] == g).to_numpy()].mean()) for g in VARIANTS},
                         "power_users_in_review": float(m[(te["group"] == "power").to_numpy()].mean()),
                         **coin_impact(te, m, inr)})
    cmp_ = pd.DataFrame(cmp_rows)
    cmp_.to_csv(out_dir / "comparison.csv", index=False)

    b, meta = boosters["model: + link & graph features"]
    model.importance(b, 20).to_csv(out_dir / "feature_importance.csv", index=False)
    model.save(b, meta, models_out)
    e2 = engine(2).fit_weights(tr0, tr0[TARGET], min_support=10)
    Path(models_out, "rules.json").write_text(json.dumps({"weights": e2.weights(), "rules_path": "config/rules_world.yaml"}))

    log("decision policy and SHAP reasons (adapted attacker, model and thresholds from before it adapted)")
    va_s, te_s = model.predict(b, meta, va0), scores[("model: + link & graph features", "adapted")]
    pol = decision_policy(va0, va_s, te1, te_s, inr)
    meta_policy = {"hold_threshold": pol["hold_threshold"], "step_up_threshold": pol["step_up_threshold"]}
    Path(models_out, "policy.json").write_text(json.dumps(meta_policy))
    summary["decision_policy"] = pol
    shap = model.shap_values(b, meta, te1)
    shap.abs().mean().sort_values(ascending=False).rename("mean_abs_shap").to_csv(out_dir / "shap_global.csv")
    top = np.argsort(-te_s)[:30]
    reasons = model.top_reasons(shap.iloc[top], 3)
    alerts = te1.iloc[top][["user_id", "group", TARGET]].assign(score=te_s[top], reasons=[", ".join(r) for r in reasons],
                                                                 rules=[", ".join(e2.explain(te1.iloc[i])) for i in top])
    alerts.to_csv(out_dir / "alerts_with_reasons.csv", index=False)

    log("Louvain communities vs true rings; attacker economics")
    lv = []
    for world, t in (("naive", t0), ("adapted", t1)):
        lp = graph.louvain_purity(t, seed=seed).assign(attacker=world)
        lv.append(lp)
        farm = lp[lp["farmer_share"] >= 0.5]
        summary[f"louvain_{world}"] = {
            "communities": int(len(lp)), "farm_communities": int(len(farm)),
            "median_farmer_share_of_farm_communities": float(farm["farmer_share"].median()) if len(farm) else None,
            "mixed_communities_with_power_users": int(((lp["farmer_share"] > 0) & (lp["power_users"] > 0)).sum()),
        }
    pd.concat(lv).to_csv(out_dir / "louvain.csv", index=False)
    economics({"naive": (t0, f0), "adapted": (t1, f1)}, inr).to_csv(out_dir / "attacker_economics.csv", index=False)

    k = f"{REVIEW_FRAC:.1%}"
    summary["headline"] = {
        f"{a} | {w}": {"pr_auc": round(float(p), 3), f"recall@{k}": round(float(rc), 3), f"precision@{k}": round(float(pr), 3)}
        for a, w, p, rc, pr in cmp_[["approach", "attacker", "pr_auc", f"recall@{k}", f"precision@{k}"]].itertuples(index=False)
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    from . import figures
    figures.make_all(out_dir)
    log(f"done -> {out_dir}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/world")
    p.add_argument("--models", default="models/world")
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    run(a.out, a.models, a.quick)


if __name__ == "__main__":
    main()
