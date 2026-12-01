import numpy as np
import pandas as pd
import pytest


def make_txn(n_cards: int = 40, per_card: int = 12, seed: int = 0) -> pd.DataFrame:
    """Small IEEE-CIS-shaped frame. Card 0 gets a burst (velocity) and a new device."""
    rng = np.random.default_rng(seed)
    rows, tid = [], 1
    for c in range(n_cards):
        t = np.sort(rng.uniform(0, 10 * 86400, per_card))
        for i, ts in enumerate(t):
            rows.append(
                {
                    "TransactionID": tid,
                    "isFraud": 0,
                    "TransactionDT": float(ts),
                    "TransactionAmt": float(rng.uniform(10, 100)),
                    "card1": 1000 + c,
                    "card2": 100.0,
                    "card3": 150.0,
                    "card4": "visa",
                    "card5": 200.0,
                    "card6": "debit",
                    "addr1": 300.0,
                    "D1": 0.0,  # card first seen at t=0 -> stable key
                    "P_emaildomain": "gmail.com",
                    "R_emaildomain": None,
                    "DeviceType": "desktop",
                    "DeviceInfo": f"dev{c}",
                    "id_30": "Windows 10",
                    "id_31": "chrome",
                    "id_33": "1920x1080",
                }
            )
            tid += 1
    df = pd.DataFrame(rows)
    # D1 should track card age so the key is constant per card: age = ts/86400 - first_seen_day
    df["D1"] = df["TransactionDT"] / 86400.0
    # card 0: 6 txns within minutes, from a brand-new device, then flagged as fraud
    burst0 = df.index[df["card1"] == 1000][-6:]
    base = df.loc[burst0[0], "TransactionDT"]
    for k, idx in enumerate(burst0):
        df.loc[idx, "TransactionDT"] = base + 60.0 * k
        df.loc[idx, "DeviceInfo"] = "evil_device"
        df.loc[idx, "isFraud"] = 1
        df.loc[idx, "TransactionAmt"] = 3.0
    df["D1"] = df["TransactionDT"] / 86400.0
    return df.sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)


@pytest.fixture(scope="session")
def txn():
    return make_txn()
