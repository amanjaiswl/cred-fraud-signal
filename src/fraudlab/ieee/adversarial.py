"""Adversarial robustness on REAL fraud rows.

We take the test-period fraud transactions and let the attacker change what their
capability allows, then re-score with thresholds frozen from the unperturbed test scores.

  cheap      slow down and look normal: velocity counters reset, amount set to a typical
             amount, normal hour of day.
  medium     cheap + spoof a device/browser/email profile copied from a random good user
             (so the device is "known" for the card, not new).
  expensive  medium + a fresh, aged, clean identity: card/address fields, vendor counters
             (C*, D*, M*) and all history/graph features copied from a random good user.

Values are copied from real legitimate rows, so perturbed rows stay realistic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CHEAP = ["card_txn_1h", "card_txn_24h", "card_small_24h", "amt_ratio", "TransactionAmt", "hour_of_day"]
MEDIUM = [
    "device_new_for_card",
    "device_distinct_cards",
    "DeviceType",
    "DeviceInfo",
    "id_30",
    "id_31",
    "P_emaildomain",
    "R_emaildomain",
    "email_mismatch",
    "device_known_fraud",
    "device_matured_txn",
]
EXPENSIVE = (
    ["card1", "card2", "card3", "card4", "card5", "card6", "addr1", "addr2", "dist1"]
    + [f"C{i}" for i in range(1, 15)]
    + [f"D{i}" for i in range(1, 16)]
    + [f"M{i}" for i in range(1, 10)]
    + ["card_prior_txn", "card_first_seen", "card_known_fraud", "card_matured_txn"]
    + ["comp_entities", "comp_known_fraud", "comp_fraud_rate", "comp_linked", "ProductCD"]
)
TIERS = {"none": [], "cheap": CHEAP, "medium": CHEAP + MEDIUM, "expensive": CHEAP + MEDIUM + EXPENSIVE}


def perturb(test: pd.DataFrame, tier: str, seed: int = 0) -> pd.DataFrame:
    """Return the fraud rows of `test` after the attacker's changes."""
    rng = np.random.default_rng(seed)
    fraud = test[test["isFraud"] == 1].copy()
    good = test[test["isFraud"] == 0]
    cols = [c for c in TIERS[tier] if c in test.columns]
    if not cols:
        return fraud
    donors = good.iloc[rng.integers(0, len(good), len(fraud))]
    # Cheap changes are "behave like a normal user": reset counters, typical amount, normal hour.
    for c in cols:
        if c in ("card_txn_1h", "card_txn_24h", "card_small_24h"):
            fraud[c] = 0
        elif c == "amt_ratio":
            fraud[c] = 1.0
        else:
            fraud[c] = donors[c].to_numpy()
    if "device_new_for_card" in cols:
        fraud["device_new_for_card"] = 0
    return fraud


def robustness(test: pd.DataFrame, scorers: dict, frac: float = 0.01, seed: int = 0) -> pd.DataFrame:
    """scorers: name -> function(df) -> scores. Threshold per scorer = top `frac` of the
    UNPERTURBED test scores, then recall on perturbed fraud rows at that fixed threshold."""
    rows = []
    for name, fn in scorers.items():
        s = np.asarray(fn(test))
        thr = np.quantile(s, 1 - frac)
        for tier in TIERS:
            pf = perturb(test, tier, seed)
            ps = np.asarray(fn(pf))
            rows.append({"detector": name, "attacker": tier, "recall": float((ps >= thr).mean())})
    return pd.DataFrame(rows)
