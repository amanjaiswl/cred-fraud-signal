"""Load the IEEE-CIS Fraud Detection files into one parquet table."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

RAW_TXN = "train_transaction.csv"
RAW_ID = "train_identity.csv"
PARQUET = "transactions.parquet"


def build_parquet(raw_dir: str | Path, out_dir: str | Path) -> Path:
    """Left-join identity onto transactions and write a single parquet file.

    Identity rows exist for only ~24% of transactions, so a left join keeps
    every transaction (missing identity = NULL), which is itself a signal.
    """
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    txn, ident = raw_dir / RAW_TXN, raw_dir / RAW_ID
    for f in (txn, ident):
        if not f.exists():
            raise FileNotFoundError(
                f"{f} not found. Download train_transaction.csv and train_identity.csv "
                "from kaggle.com/c/ieee-fraud-detection/data into data/raw/."
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / PARQUET
    con = duckdb.connect()
    con.execute(
        f"""
        COPY (
            SELECT t.*, i.* EXCLUDE (TransactionID)
            FROM read_csv_auto('{txn}', sample_size=-1) t
            LEFT JOIN read_csv_auto('{ident}', sample_size=-1) i USING (TransactionID)
            ORDER BY TransactionDT, TransactionID
        ) TO '{out}' (FORMAT PARQUET)
        """
    )
    return out


def load(parquet_path: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Load the joined table. Pass `columns` to keep memory low (the file has 434 columns)."""
    if columns is not None:
        import pyarrow.parquet as pq

        have = set(pq.ParquetFile(parquet_path).schema_arrow.names)
        columns = [c for c in columns if c in have]
    df = pd.read_parquet(parquet_path, columns=columns)
    if columns is not None:
        f64 = [c for c in df.columns if df[c].dtype == "float64" and c not in ("TransactionDT", "TransactionAmt")]
        df[f64] = df[f64].astype("float32")
    return df


def time_split(df: pd.DataFrame, train_frac: float = 0.7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by time (not randomly): train on the past, evaluate on the future."""
    cutoff = df["TransactionDT"].quantile(train_frac)
    return df[df["TransactionDT"] <= cutoff].copy(), df[df["TransactionDT"] > cutoff].copy()
