"""Tiny scoring service: rules (explainable) + optional model score.

    uvicorn fraudlab.api:app --port 8000

In production the history signals (velocity, device novelty, ...) would come from a
feature store / streaming job; this service takes them as inputs and scores them.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import model as model_mod
from . import rules as rules_mod
from .signals import SIGNAL_COLUMNS

MODEL_DIR = Path(os.environ.get("FRAUDLAB_MODEL_DIR", "models"))
REVIEW_THRESHOLD = float(os.environ.get("FRAUDLAB_REVIEW_THRESHOLD", "1.0"))

app = FastAPI(title="Fraud Signal Lab", version="0.1.0")


class ScoreRequest(BaseModel):
    transaction_id: Optional[str] = None
    features: dict[str, Optional[float | str]] = Field(
        default_factory=dict,
        description="Signal values (card_txn_1h, device_new_for_card, ...) and raw fields.",
    )


class ScoreResponse(BaseModel):
    transaction_id: Optional[str]
    rule_score: float
    fired_rules: list[str]
    model_score: Optional[float]
    decision: str


def _load_engine() -> rules_mod.RuleEngine:
    cfg_path = MODEL_DIR / "rules.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        engine = rules_mod.RuleEngine(rules_mod.make_rules(cfg.get("thresholds")))
        for r in engine.rules:
            r.weight = float(cfg.get("weights", {}).get(r.name, r.weight))
        return engine
    return rules_mod.RuleEngine()


def _load_model():
    try:
        if (MODEL_DIR / "model.txt").exists():
            return model_mod.load(MODEL_DIR)
    except Exception:  # model is optional; rules still work
        pass
    return None, None


ENGINE = _load_engine()
BOOSTER, META = _load_model()


def _frame(features: dict) -> pd.DataFrame:
    row = {c: None for c in SIGNAL_COLUMNS}
    row.update(features)
    df = pd.DataFrame([row])
    for c in SIGNAL_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": BOOSTER is not None, "rules": len(ENGINE.rules)}


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest) -> ScoreResponse:
    df = _frame(req.features)
    fired = ENGINE.explain(df.iloc[0])
    rule_score = float(ENGINE.score(df)[0])
    model_score = None
    if BOOSTER is not None:
        try:
            full = pd.DataFrame([{**{c: None for c in META["num"] + META["cat"]}, **req.features}])
            for c in META["num"]:
                full[c] = pd.to_numeric(full[c], errors="coerce")
            model_score = float(model_mod.predict(BOOSTER, META, full)[0])
        except Exception:
            model_score = None
    decision = "review" if rule_score >= REVIEW_THRESHOLD else "allow"
    return ScoreResponse(
        transaction_id=req.transaction_id,
        rule_score=rule_score,
        fired_rules=fired,
        model_score=model_score,
        decision=decision,
    )


# ---------------------------------------------------------------- rewards world (SYNTHETIC)
WORLD_DIR = Path(os.environ.get("FRAUDLAB_WORLD_DIR", "models/world"))


class UserScoreRequest(BaseModel):
    user_id: Optional[str] = None
    features: dict[str, Optional[float]] = Field(
        default_factory=dict,
        description="User features at the end of the coin hold (accounts_per_device, cycle_ratio_7d, ring_score, ...).",
    )


class UserScoreResponse(BaseModel):
    user_id: Optional[str]
    decision: str  # hold_coins | step_up | allow
    fired_rules: list[str]
    model_score: Optional[float]
    reasons: list[str]


def _load_world():
    from .world.pipeline import RULES_PATH

    engine = rules_mod.RuleEngine(rules_mod.make_rules(path=RULES_PATH))
    booster = meta = policy = None
    try:
        if (WORLD_DIR / "rules.json").exists():
            w = json.loads((WORLD_DIR / "rules.json").read_text())["weights"]
            for r in engine.rules:
                r.weight = float(w.get(r.name, r.weight))
        if (WORLD_DIR / "model.txt").exists():
            booster, meta = model_mod.load(WORLD_DIR)
            policy = json.loads((WORLD_DIR / "policy.json").read_text())
    except Exception:  # the rules still work without a trained model
        booster = meta = policy = None
    return engine, booster, meta, policy


WORLD_ENGINE, WORLD_BOOSTER, WORLD_META, WORLD_POLICY = _load_world()


@app.post("/score_user", response_model=UserScoreResponse)
def score_user(req: UserScoreRequest) -> UserScoreResponse:
    """Decide what to do with a user's coins when their 21-day hold ends."""
    df = pd.DataFrame([req.features]).apply(pd.to_numeric, errors="coerce")
    fired = WORLD_ENGINE.explain(df.iloc[0])
    model_score, reasons = None, []
    if WORLD_BOOSTER is not None:
        full = df.reindex(columns=WORLD_META["num"])
        model_score = float(model_mod.predict(WORLD_BOOSTER, WORLD_META, full)[0])
        reasons = model_mod.top_reasons(model_mod.shap_values(WORLD_BOOSTER, WORLD_META, full), 3)[0]
        if model_score >= WORLD_POLICY["hold_threshold"]:
            decision = "hold_coins"
        # With a model, rules are explanations only: a lone fast_cycle hit is usually a power user.
        elif model_score >= WORLD_POLICY["step_up_threshold"]:
            decision = "step_up"
        else:
            decision = "allow"
    else:  # rules only: two or more independent rules -> hold, one -> step-up
        decision = "hold_coins" if len(fired) >= 2 else "step_up" if fired else "allow"
    return UserScoreResponse(user_id=req.user_id, decision=decision, fired_rules=fired,
                             model_score=model_score, reasons=reasons)
