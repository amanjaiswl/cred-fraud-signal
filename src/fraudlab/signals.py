"""Point-in-time signals computed in DuckDB SQL (see sql/signals.sql)."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

SQL_PATH = Path(__file__).resolve().parents[2] / "sql" / "signals.sql"

SIGNAL_COLUMNS = [
    "card_txn_1h",
    "card_txn_24h",
    "card_prior_txn",
    "card_first_seen",
    "card_small_24h",
    "amt_ratio",
    "device_new_for_card",
    "device_distinct_cards",
    "email_mismatch",
    "hour_of_day",
]

REQUIRED_INPUT = [
    "TransactionID",
    "TransactionDT",
    "TransactionAmt",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "P_emaildomain",
    "R_emaildomain",
    "D1",
    "DeviceType",
    "DeviceInfo",
    "id_30",
    "id_31",
    "id_33",
]


def compute_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with signal columns appended (one row per TransactionID).

    Signals look strictly backwards in time, so they are valid at scoring time.
    """
    missing = [c for c in REQUIRED_INPUT if c not in df.columns]
    if missing:
        raise ValueError(f"missing input columns: {missing}")
    con = duckdb.connect()
    try:
        con.register("txn", df[REQUIRED_INPUT])
        sig = con.execute(SQL_PATH.read_text()).df()
    finally:
        con.close()
    out = df.merge(sig, on="TransactionID", how="left", validate="one_to_one")
    for c in ("card_first_seen", "device_new_for_card", "email_mismatch"):
        out[c] = out[c].fillna(0).astype(int)
    return out
