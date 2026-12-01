import numpy as np
import pandas as pd

from fraudlab import evaluate, rules, signals


def test_rules_fire_on_burst_and_weights_are_learned(txn):
    out = signals.compute_signals(txn)
    engine = rules.RuleEngine(rules.make_rules({"velocity_1h": 3})).fit_weights(
        out, out["isFraud"], min_support=1, prior_strength=1.0
    )
    fired = engine.fired(out)
    assert fired["velocity_1h"].sum() > 0
    assert fired.loc[out["isFraud"] == 1, "new_device_existing_card"].any()
    assert engine.score(out)[out["isFraud"] == 1].mean() > engine.score(out)[out["isFraud"] == 0].mean()


def test_explain_names_fired_rules(txn):
    out = signals.compute_signals(txn)
    row = out[out["DeviceInfo"] == "evil_device"].iloc[0]
    assert "new_device_existing_card" in rules.RuleEngine().explain(row)


def test_gate_disables_rules_that_do_not_hold_up():
    df = pd.DataFrame({"card_txn_1h": [5] * 100 + [0] * 900, "isFraud": [0] * 100 + [1] * 900})
    # fabricate a frame carrying all columns the rules read
    for c in ["card_txn_24h", "card_small_24h", "amt_ratio", "device_new_for_card",
              "device_distinct_cards", "email_mismatch", "card_first_seen", "hour_of_day"]:
        df[c] = 0
    engine = rules.RuleEngine(rules.make_rules({"velocity_1h": 3}))
    for r in engine.rules:
        r.weight = 1.0
    off = engine.gate_on_validation(df, df["isFraud"])
    assert "velocity_1h" in off  # fires only on non-fraud -> lift 0 -> switched off


def test_precision_at_review_capacity_perfect_ranking():
    y = np.array([1] * 10 + [0] * 990)
    s = y.astype(float)
    r = evaluate.at_review_capacity(y, s, frac=0.01)
    assert r["precision"] == 1.0 and r["recall"] == 1.0 and r["flagged"] == 10


def test_ties_do_not_favour_row_order():
    y = np.array([1] * 50 + [0] * 950)  # fraud only at the start
    s = np.zeros(1000)  # all tied
    precisions = [evaluate.at_review_capacity(y, s, 0.1, seed=k)["precision"] for k in range(20)]
    assert 0.0 < np.mean(precisions) < 0.12  # ~ base rate (0.05), not 0.5 from taking first rows


def test_tune_threshold_respects_support_floor():
    df = pd.DataFrame({"x": list(range(1000))})
    y = pd.Series([1 if v >= 998 else 0 for v in range(1000)])  # only the last 2 are fraud
    t = rules.tune_threshold(df, y, "x", [10, 500, 998], min_support=0.05)
    assert t != 998  # 2 rows (0.2%) is below the 5% support floor
