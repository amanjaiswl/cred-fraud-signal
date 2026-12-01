"""Rewards world (SYNTHETIC): determinism, no future leakage, the adapt-and-recover story, API."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraudlab.api import app
from fraudlab.world import features, graph, pipeline, simulate

DAY = 86400


@pytest.fixture(scope="module")
def cfg():
    c = simulate.load_config()
    c.update(n_users=4000, farmer_share=0.06, seed=3)
    return c


@pytest.fixture(scope="module")
def worlds(cfg):
    return {lvl: simulate.simulate(cfg, level=lvl) for lvl in (0, 1)}


def _feats(cfg, t):
    return graph.graph_features(t, features.user_features(t, cfg["observe_days"]))


def test_simulator_is_deterministic(cfg, worlds):
    again = simulate.simulate(cfg, level=0)
    for name, df in worlds[0].items():
        pd.testing.assert_frame_equal(df, again[name])


def test_adapting_changes_only_farmers(worlds):
    u0, u1 = worlds[0]["users"], worlds[1]["users"]
    honest = u0["is_farmer"] == 0
    pd.testing.assert_frame_equal(u0[honest], u1[honest])


def test_features_use_no_future_events(cfg, worlds):
    """Deleting every event after day 40 must not change features of users scored by day 40."""
    t = worlds[0]
    cut = 40 * DAY
    ts_col = {"user_devices": "first_seen_ts", "bill_payments": "ts", "upi_txns": "ts",
              "coin_ledger": "ts", "referrals": "ts", "redemptions": "ts"}
    past = {k: (v[v[ts_col[k]] <= cut] if k in ts_col else v) for k, v in t.items()}
    a, b = _feats(cfg, t), _feats(cfg, past)
    done = a["score_ts"] <= cut
    assert done.sum() > 100
    cols = features.FEATURES + graph.GRAPH_FEATURES
    pd.testing.assert_frame_equal(a.loc[done, cols].reset_index(drop=True),
                                  b.loc[done, cols].reset_index(drop=True), check_dtype=False)


def test_attacker_adapts_and_v2_recovers(cfg, worlds):
    recall = {}
    for lvl, t in worlds.items():
        f = _feats(cfg, t)
        y = f["is_farmer"].to_numpy() == 1
        for v in (1, 2):
            fired = pipeline.engine(v).fired(f).any(axis=1).to_numpy()
            recall[(lvl, v)] = fired[y].mean()
            if v == 2:
                assert fired[~y].mean() < 0.05  # false-positive rate stays small
    assert recall[(0, 1)] > 0.95  # v1 catches naive farmers
    assert recall[(1, 1)] < 0.8  # adapted farmers slip past v1
    assert recall[(1, 2)] > recall[(1, 1)] + 0.15  # v2 (links between accounts) recovers


def test_score_user_api():
    client = TestClient(app)
    farm = {"accounts_per_device": 9, "emulator": 1, "bonus_share": 0.9, "bill_count": 1,
            "first_earn_age_h": 2, "address_shared_users": 12, "ring_score": 10}
    r = client.post("/score_user", json={"user_id": "u1", "features": farm})
    assert r.status_code == 200
    body = r.json()
    assert {"device_farm", "emulator", "bonus_hunter"} <= set(body["fired_rules"])
    assert body["decision"] in {"hold_coins", "step_up"}
    honest = {"accounts_per_device": 1, "bill_count": 3, "bonus_share": 0.05, "first_earn_age_h": 200}
    assert client.post("/score_user", json={"features": honest}).json()["fired_rules"] == []
