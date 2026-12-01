"""Entity label history under a label delay, plus label-structure analysis."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

SQL = Path(__file__).resolve().parents[3] / "sql" / "history.sql"
DAY = 86400
HISTORY_COLUMNS = ["card_known_fraud", "card_matured_txn", "device_known_fraud", "device_matured_txn"]


def history_features(df: pd.DataFrame, delay_days: float = 30) -> pd.DataFrame:
    """Per-row counts of CONFIRMED fraud on the same card / device, using only labels
    that have matured (transaction at least `delay_days` before this row)."""
    end_s = max(1, int(delay_days * DAY))
    con = duckdb.connect()
    try:
        con.register("h", df[["TransactionID", "TransactionDT", "isFraud", "card_key", "device_fp"]])
        out = con.execute(SQL.read_text().format(end_s=end_s)).df()
    finally:
        con.close()
    return out


def add_history(df: pd.DataFrame, delay_days: float = 30) -> pd.DataFrame:
    h = history_features(df, delay_days)
    return df.drop(columns=[c for c in HISTORY_COLUMNS if c in df.columns]).merge(
        h, on="TransactionID", how="left", validate="one_to_one"
    )


def label_structure(df: pd.DataFrame) -> dict:
    """How much of the fraud is 'repeat' fraud on an entity that already committed fraud?"""
    d = df.sort_values(["TransactionDT", "TransactionID"])
    prior = d.groupby("card_key")["isFraud"].cumsum() - d["isFraud"]
    f = d[d["isFraud"] == 1]
    ent = d.groupby("card_key")["isFraud"].agg(["size", "sum"])
    fe = ent[ent["sum"] > 0]
    span = f.groupby("card_key")["TransactionDT"].agg(lambda s: (s.max() - s.min()) / DAY)
    first = f.groupby("card_key")["TransactionDT"].min()
    d2 = d.join(first.rename("first_fraud_dt"), on="card_key", how="inner")
    after = d2[d2["TransactionDT"] > d2["first_fraud_dt"]]
    return {
        "transactions": int(len(d)),
        "fraud_transactions": int(len(f)),
        "entities": int(len(ent)),
        "fraud_entities": int(len(fe)),
        "share_fraud_txn_on_entity_with_earlier_fraud": float((prior[f.index] > 0).mean()),
        "share_fraud_entities_all_fraud": float((fe["sum"] == fe["size"]).mean()),
        "fraud_share_after_first_fraud": float(after["isFraud"].mean()),
        "fraud_entity_span_days_median": float(span.median()),
        "fraud_entity_span_days_p90": float(span.quantile(0.9)),
        "share_fraud_entities_active_beyond_30d": float((span > 30).mean()),
    }


def first_fraud_mask(df: pd.DataFrame) -> np.ndarray:
    """True for legit rows and for the FIRST fraud row of each entity; False for repeat fraud.
    Evaluating on this mask measures detection of NEW fraud, not re-recognising known bad actors."""
    d = df[["card_key", "TransactionDT", "TransactionID", "isFraud"]]
    d = d.sort_values(["TransactionDT", "TransactionID"])
    prior = d.groupby("card_key")["isFraud"].cumsum() - d["isFraud"]
    keep = (d["isFraud"] == 0) | (prior == 0)
    return keep.loc[df.index].to_numpy()
