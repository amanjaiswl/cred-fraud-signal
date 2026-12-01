"""LightGBM models with explicit feature sets, native TreeSHAP reasons, and an
Isolation Forest unsupervised baseline."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .signals import SIGNAL_COLUMNS

RAW_NUMERIC = ["TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "addr2", "dist1"]
RAW_NUMERIC += [f"C{i}" for i in range(1, 15)] + [f"D{i}" for i in range(1, 16)]
RAW_CATEGORICAL = [
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "DeviceInfo",
    "id_30",
    "id_31",
] + [f"M{i}" for i in range(1, 10)]

PARAMS = dict(
    objective="binary",
    learning_rate=0.05,
    num_leaves=63,
    min_data_in_leaf=100,
    feature_fraction=0.7,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=5.0,
    verbose=-1,
    num_threads=8,
)


def feature_columns(df: pd.DataFrame, use_signals: bool = True, extra: list[str] | None = None):
    """(numeric, categorical) columns present in df. v1-compatible signature."""
    num = [c for c in RAW_NUMERIC if c in df.columns]
    if use_signals:
        num += [c for c in SIGNAL_COLUMNS if c in df.columns]
    num += [c for c in (extra or []) if c in df.columns and c not in num]
    cat = [c for c in RAW_CATEGORICAL if c in df.columns]
    return num, cat


def prepare(df: pd.DataFrame, num: list[str], cat: list[str], categories: dict | None = None):
    """Return (X, categories). Categories are fixed from train and reused later, so unseen
    levels become NaN rather than leaking information from later data."""
    X = df.reindex(columns=num + cat).copy()
    for c in num:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    categories = dict(categories or {})
    for c in cat:
        if c not in categories:
            categories[c] = X[c].astype("string").value_counts().head(200).index.tolist()
        X[c] = pd.Categorical(X[c].astype("string"), categories=categories[c])
    return X, categories


def train(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    target: str = "isFraud",
    use_signals: bool = True,
    seed: int = 0,
    num: list[str] | None = None,
    cat: list[str] | None = None,
    extra: list[str] | None = None,
):
    if num is None or cat is None:
        num, cat = feature_columns(train_df, use_signals, extra)
    Xtr, cats = prepare(train_df, num, cat)
    Xva, _ = prepare(valid_df, num, cat, cats)
    params = {**PARAMS, "seed": seed}
    dtr = lgb.Dataset(Xtr, train_df[target], categorical_feature=cat, free_raw_data=False)
    dva = lgb.Dataset(Xva, valid_df[target], reference=dtr, categorical_feature=cat)
    booster = lgb.train(
        params,
        dtr,
        num_boost_round=1000,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    meta = {"num": num, "cat": cat, "categories": cats}
    return booster, meta


def predict(booster, meta: dict, df: pd.DataFrame) -> np.ndarray:
    X, _ = prepare(df, meta["num"], meta["cat"], meta["categories"])
    return booster.predict(X, num_iteration=booster.best_iteration or None)


def shap_values(booster, meta: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Per-row TreeSHAP contributions (log-odds), via LightGBM's native implementation."""
    X, _ = prepare(df, meta["num"], meta["cat"], meta["categories"])
    contrib = booster.predict(X, num_iteration=booster.best_iteration or None, pred_contrib=True)
    return pd.DataFrame(contrib[:, :-1], columns=meta["num"] + meta["cat"], index=df.index)


def top_reasons(shap_df: pd.DataFrame, k: int = 3) -> list[list[str]]:
    """Names of the k features pushing each row's score up the most."""
    vals = shap_df.to_numpy()
    cols = np.array(shap_df.columns)
    order = np.argsort(-vals, axis=1)[:, :k]
    return [[c for c, v in zip(cols[o], vals[i, o]) if v > 0] for i, o in enumerate(order)]


def importance(booster, top: int = 15) -> pd.DataFrame:
    imp = pd.DataFrame({"feature": booster.feature_name(), "gain": booster.feature_importance("gain")})
    imp["gain_share"] = imp["gain"] / imp["gain"].sum()
    return imp.sort_values("gain", ascending=False).head(top).reset_index(drop=True)


def isolation_forest(train_df: pd.DataFrame, test_df: pd.DataFrame, cols: list[str], seed: int = 0):
    """Unsupervised baseline: higher score = more anomalous. Trained without labels."""
    tr = train_df[cols].apply(pd.to_numeric, errors="coerce")
    med = tr.median()
    iso = IsolationForest(n_estimators=200, max_samples=50000, random_state=seed, n_jobs=8)
    iso.fit(tr.fillna(med))
    te = test_df[cols].apply(pd.to_numeric, errors="coerce").fillna(med)
    return -iso.score_samples(te)


def save(booster, meta: dict, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(out / "model.txt"), num_iteration=booster.best_iteration or None)
    (out / "meta.json").write_text(json.dumps(meta))


def load(out_dir: str | Path):
    out = Path(out_dir)
    booster = lgb.Booster(model_file=str(out / "model.txt"))
    meta = json.loads((out / "meta.json").read_text())
    return booster, meta
