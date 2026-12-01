"""Metrics that reflect how fraud teams work: a fixed review budget."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def _top_k_mask(score: np.ndarray, frac: float, seed: int = 0) -> np.ndarray:
    """Flag the top `frac` of rows by score. Ties are broken randomly (not by row
    order, which would silently favour early/late transactions)."""
    n = len(score)
    k = max(1, int(np.ceil(frac * n)))
    rng = np.random.default_rng(seed)
    tiebreak = rng.random(n)
    order = np.lexsort((tiebreak, -np.asarray(score, dtype=float)))
    mask = np.zeros(n, dtype=bool)
    mask[order[:k]] = True
    return mask


def at_review_capacity(y, score, frac: float = 0.01, seed: int = 0) -> dict:
    """Precision / recall / lift if analysts can review the top `frac` of traffic."""
    y = np.asarray(y).astype(int)
    mask = _top_k_mask(np.asarray(score), frac, seed)
    tp = int(y[mask].sum())
    flagged = int(mask.sum())
    base = y.mean()
    precision = tp / flagged
    return {
        "review_frac": frac,
        "flagged": flagged,
        "precision": precision,
        "recall": tp / max(1, int(y.sum())),
        "lift": precision / base if base > 0 else float("nan"),
    }


def summarize(y, score, fracs=(0.005, 0.01, 0.05)) -> dict:
    y = np.asarray(y).astype(int)
    out = {
        "n": int(len(y)),
        "base_rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
    }
    for f in fracs:
        r = at_review_capacity(y, score, f)
        out[f"precision@{f:.1%}"] = r["precision"]
        out[f"recall@{f:.1%}"] = r["recall"]
        out[f"lift@{f:.1%}"] = r["lift"]
    return out


def false_positive_cost(y, flagged, cost_fp: float = 1.0, cost_fn: float = 50.0) -> float:
    """Toy cost model: reviewing a good user costs `cost_fp`, missing fraud `cost_fn`."""
    y = np.asarray(y).astype(int)
    flagged = np.asarray(flagged).astype(bool)
    fp = int(((~(y == 1)) & flagged).sum())
    fn = int(((y == 1) & ~flagged).sum())
    return fp * cost_fp + fn * cost_fn


def signal_table(df: pd.DataFrame, y_col: str, conditions: dict[str, pd.Series]) -> pd.DataFrame:
    """Hypothesis table: for each named boolean condition, how risky is it?"""
    y = df[y_col].astype(int)
    base = y.mean()
    rows = []
    for name, cond in conditions.items():
        cond = cond.fillna(False).astype(bool)
        n = int(cond.sum())
        prec = float(y[cond].mean()) if n else float("nan")
        rows.append(
            {
                "signal": name,
                "support": n / len(df),
                "precision": prec,
                "lift": prec / base if n and base > 0 else float("nan"),
                "recall": float(y[cond].sum() / max(1, y.sum())),
            }
        )
    return pd.DataFrame(rows).sort_values("lift", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- v2: thresholds, entities, decisions
def top_k_mask(score, frac: float, seed: int = 0) -> np.ndarray:
    return _top_k_mask(np.asarray(score), frac, seed)


def entity_detection(df: pd.DataFrame, flagged, entity_col: str = "card_key") -> dict:
    """Entity-level view: of the fraud entities active in this period, how many did we alert on,
    and how much fraud got through before the first alert?"""
    d = df[[entity_col, "TransactionDT", "TransactionID", "isFraud", "TransactionAmt"]].copy()
    d["flag"] = np.asarray(flagged).astype(bool)
    d = d[d["isFraud"] == 1].sort_values(["TransactionDT", "TransactionID"])
    if d.empty:
        return {}
    d["rank"] = d.groupby(entity_col).cumcount()
    first = d[d["flag"]].groupby(entity_col)["rank"].min()
    ents = d[entity_col].unique()
    before = d.join(first.rename("first_flag"), on=entity_col)
    leaked = before[before["first_flag"].isna() | (before["rank"] < before["first_flag"])]
    return {
        "fraud_entities": int(len(ents)),
        "entities_alerted": float(len(first) / len(ents)),
        "median_fraud_txns_before_first_alert": float(first.median()) if len(first) else float("nan"),
        "fraud_amount_caught_share": float(d.loc[d["flag"], "TransactionAmt"].sum() / d["TransactionAmt"].sum()),
        "fraud_amount_before_first_alert_share": float(leaked["TransactionAmt"].sum() / d["TransactionAmt"].sum()),
    }


def _threshold_at_precision(y, s, target: float, min_flagged: int = 20) -> float:
    s = np.asarray(s, dtype=float)
    order = np.argsort(-s, kind="stable")
    ys = np.asarray(y)[order]
    n = np.arange(1, len(ys) + 1)
    prec = np.cumsum(ys) / n
    ok = np.where((prec >= target) & (n >= min_flagged))[0]
    if len(ok) == 0:
        return float("inf")
    return float(s[order][ok.max()])


def decision_policy(
    val_y, val_s, test: pd.DataFrame, test_s, block_precision: float = 0.9, review_frac: float = 0.02
) -> dict:
    """Two thresholds chosen on VALIDATION: BLOCK where precision >= block_precision,
    STEP-UP (OTP / manual review) for the rest of the top `review_frac` of traffic."""
    val_y, val_s, test_s = np.asarray(val_y), np.asarray(val_s, dtype=float), np.asarray(test_s, dtype=float)
    block_thr = _threshold_at_precision(val_y, val_s, block_precision)
    review_thr = float(np.quantile(val_s, 1 - review_frac))
    y = test["isFraud"].to_numpy()
    amt = test["TransactionAmt"].to_numpy()
    days = max(1.0, (test["TransactionDT"].max() - test["TransactionDT"].min()) / 86400)
    block = test_s >= block_thr
    step = (test_s >= review_thr) & ~block
    out = {"block_threshold": block_thr, "review_threshold": review_thr, "days": days}
    for name, m in (("block", block), ("step_up", step), ("block_or_step_up", block | step)):
        out[name] = {
            "per_day": float(m.sum() / days),
            "precision": float(y[m].mean()) if m.sum() else float("nan"),
            "recall": float(y[m].sum() / y.sum()),
            "fraud_amount_share": float(amt[m & (y == 1)].sum() / amt[y == 1].sum()),
            "good_customers_per_day": float((m & (y == 0)).sum() / days),
        }
    return out
