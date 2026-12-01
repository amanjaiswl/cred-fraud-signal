"""Rule monitoring over time: monthly precision / alert volume, and feature drift (PSI)."""

from __future__ import annotations

import numpy as np
import pandas as pd

MONTH = 30 * 86400


def month_index(df: pd.DataFrame, max_month: int = 5) -> pd.Series:
    """30-day buckets from the first transaction; the short tail is merged into the last month."""
    m = ((df["TransactionDT"] - df["TransactionDT"].min()) // MONTH).astype(int)
    return m.clip(upper=max_month)


def monthly_rule_backtest(df: pd.DataFrame, engine, months: pd.Series) -> pd.DataFrame:
    fired = engine.fired(df)
    y = df["isFraud"].to_numpy()
    rows = []
    for m in sorted(months.unique()):
        sel = (months == m).to_numpy()
        base = y[sel].mean()
        for r in engine.rules:
            f = fired[r.name].to_numpy() & sel
            n = int(f.sum())
            prec = float(y[f].mean()) if n else float("nan")
            rows.append(
                {
                    "month": int(m),
                    "rule": r.name,
                    "alerts_per_day": n / 30.0,
                    "precision": prec,
                    "lift": prec / base if n else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index. Rule of thumb: <0.1 stable, 0.1-0.25 shifting, >0.25 drifted."""
    e = pd.Series(expected).dropna().to_numpy(dtype=float)
    a = pd.Series(actual).dropna().to_numpy(dtype=float)
    if len(e) == 0 or len(a) == 0:
        return float("nan")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.unique(np.concatenate([edges, [e.min() - 1, e.max() + 1]]))
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa = np.histogram(a, edges)[0] / len(a)
    pe, pa = np.clip(pe, 1e-4, None), np.clip(pa, 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def psi_table(df: pd.DataFrame, cols: list[str], months: pd.Series, ref_months=(0, 1)) -> pd.DataFrame:
    ref = df[months.isin(ref_months)]
    rows = []
    for c in cols:
        row = {"feature": c}
        for m in sorted(months.unique()):
            if m in ref_months:
                continue
            row[f"month_{m}"] = psi(ref[c].to_numpy(), df.loc[months == m, c].to_numpy())
        rows.append(row)
    return pd.DataFrame(rows)
