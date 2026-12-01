"""A small, explainable rule engine. Rules live in YAML (config/rules_*.yaml).

Rules are named boolean conditions. Each rule gets a weight learned from the
TRAIN period only (log-lift with precision shrunk toward the base rate, floored at 0),
and a row's score is the sum of weights of the rules it fires. Every flag can be
explained by rule names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
IEEE_RULES = CONFIG_DIR / "rules_ieee.yaml"

# Backwards-compatible names used by v1 code and tests.
NIGHT_HOURS = (0, 1, 2, 3, 4, 5)


@dataclass
class Rule:
    name: str
    description: str
    fn: Callable[[pd.DataFrame], pd.Series]
    weight: float = 1.0
    columns: list[str] = field(default_factory=list)
    attacker_cost: str = "unknown"
    expr: str = ""


def _b(s) -> pd.Series:
    return pd.Series(s).fillna(False).astype(bool)


def _make_fn(expr: str, columns: list[str]) -> Callable[[pd.DataFrame], pd.Series]:
    def fn(d: pd.DataFrame) -> pd.Series:
        # A rule whose inputs are absent cannot fire (e.g. graph features before warm-up).
        if any(c not in d.columns for c in columns):
            return pd.Series(False, index=d.index)
        sub = d[columns].apply(pd.to_numeric, errors="coerce")
        out = sub.eval(expr, engine="python")
        return _b(out).set_axis(d.index)

    return fn


def load_config(path: str | Path = IEEE_RULES) -> list[dict]:
    return yaml.safe_load(Path(path).read_text())["rules"]


def make_rules(
    th: dict | None = None, path: str | Path = IEEE_RULES, max_version: int | None = None
) -> list[Rule]:
    """Build rules from YAML. `th` overrides thresholds by rule name; `max_version` keeps
    only rules introduced up to that version (e.g. v1 rules before the attacker adapted)."""
    th = th or {}
    rules = []
    for spec in load_config(path):
        if max_version is not None and spec.get("version", 1) > max_version:
            continue
        t = th.get(spec["name"], spec.get("t"))
        expr = spec["expr"].format(t=t) if "{t}" in spec["expr"] else spec["expr"]
        desc = spec["description"].format(t=t) if "{t}" in spec["description"] else spec["description"]
        cols = spec.get("columns", [])
        rules.append(
            Rule(
                name=spec["name"],
                description=desc,
                fn=_make_fn(expr, cols),
                columns=cols,
                attacker_cost=spec.get("attacker_cost", "unknown"),
                expr=expr,
            )
        )
    return rules


def rule_columns(path: str | Path = IEEE_RULES) -> list[str]:
    cols: list[str] = []
    for spec in load_config(path):
        cols += [c for c in spec.get("columns", []) if c not in cols]
    return cols


def tune_all(df: pd.DataFrame, y: pd.Series, path: str | Path = IEEE_RULES) -> dict:
    """Tune every rule that declares a `tune` grid (single-column `>=` rules)."""
    out = {}
    for spec in load_config(path):
        if "tune" in spec and len(spec.get("columns", [])) == 1:
            out[spec["name"]] = tune_threshold(df, y, spec["columns"][0], spec["tune"])
    return out


class RuleEngine:
    def __init__(self, rules: list[Rule] | None = None):
        self.rules = rules or make_rules()

    def fired(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({r.name: r.fn(df).to_numpy() for r in self.rules}, index=df.index)

    def fit_weights(
        self, df: pd.DataFrame, y: pd.Series, min_support: int = 50, prior_strength: float = 200.0
    ) -> "RuleEngine":
        """weight = max(0, log(smoothed precision / base_rate)); tiny-support rules get 0.

        Precision is shrunk toward the base rate (`prior_strength` pseudo-rows) so a rule
        that fires rarely cannot earn a huge weight from a lucky handful of fraud cases."""
        y = np.asarray(y).astype(int)
        base = y.mean()
        fired = self.fired(df)
        for r in self.rules:
            m = fired[r.name].to_numpy()
            if m.sum() < min_support:
                r.weight = 0.0
                continue
            prec = (y[m].sum() + prior_strength * base) / (m.sum() + prior_strength)
            r.weight = float(max(0.0, np.log(max(prec, 1e-9) / base)))
        return self

    def gate_on_validation(self, df: pd.DataFrame, y: pd.Series, min_lift: float = 1.0) -> list[str]:
        """Switch off rules that no longer beat the base rate on LATER data (rule decay).
        Returns the names of disabled rules."""
        y = np.asarray(y).astype(int)
        base = y.mean()
        fired = self.fired(df)
        off = []
        for r in self.rules:
            m = fired[r.name].to_numpy()
            lift = (y[m].mean() / base) if m.sum() >= 30 else 0.0
            if lift < min_lift and r.weight > 0:
                r.weight = 0.0
                off.append(r.name)
        return off

    def score(self, df: pd.DataFrame) -> np.ndarray:
        fired = self.fired(df)
        w = np.array([r.weight for r in self.rules])
        return fired.to_numpy().astype(float) @ w

    def explain(self, row: pd.Series | dict) -> list[str]:
        d = pd.DataFrame([dict(row)])
        return [r.name for r in self.rules if bool(r.fn(d).iloc[0])]

    def weights(self) -> dict:
        return {r.name: r.weight for r in self.rules}

    def report(self, df: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        y = np.asarray(y).astype(int)
        base = y.mean()
        fired = self.fired(df)
        rows = []
        for r in self.rules:
            m = fired[r.name].to_numpy()
            n = int(m.sum())
            prec = float(y[m].mean()) if n else float("nan")
            rows.append(
                {
                    "rule": r.name,
                    "attacker_cost": r.attacker_cost,
                    "weight": round(r.weight, 3),
                    "alerts": n,
                    "support": n / len(y),
                    "precision": prec,
                    "lift": prec / base if n else float("nan"),
                    "recall": float(y[m].sum() / max(1, y.sum())),
                }
            )
        return pd.DataFrame(rows).sort_values("lift", ascending=False).reset_index(drop=True)


def tune_threshold(
    df: pd.DataFrame,
    y: pd.Series,
    col: str,
    grid: list[float],
    min_support: float = 0.005,
) -> float:
    """Pick the threshold with the highest lift among those with enough support (>= min_support
    of rows). Support floor stops the search from picking a tiny, lucky corner."""
    y = np.asarray(y).astype(int)
    x = df[col].to_numpy(dtype=float)
    best, best_lift = grid[0], -1.0
    for t in grid:
        m = np.nan_to_num(x, nan=-np.inf) >= t
        if m.mean() < min_support or m.sum() == 0:
            continue
        lift = y[m].mean() / y.mean()
        if lift > best_lift:
            best, best_lift = t, lift
    return best
