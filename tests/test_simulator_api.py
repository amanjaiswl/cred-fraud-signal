from fastapi.testclient import TestClient

from fraudlab import simulator
from fraudlab.api import app

SMALL = simulator.SimConfig(n_legit=3000, n_rings=8, ring_size=30, seed=1)


def test_simulator_is_deterministic():
    a = simulator.simulate(1, SMALL)
    b = simulator.simulate(1, SMALL)
    assert a.equals(b)


def test_adaptation_breaks_v1_and_graph_rule_restores_detection():
    res = simulator.run_rounds(SMALL).set_index(["attacker", "detector"])
    assert res.loc[("naive", "v1 per-account"), "recall"] > 0.9
    assert res.loc[("evasive", "v1 per-account"), "recall"] < 0.2  # adaptation works
    assert res.loc[("rooted", "v1 per-account"), "recall"] < 0.2
    assert res.loc[("rooted", "v2 + graph link"), "recall"] > 0.9  # graph link recovers it


def test_graph_rule_has_low_false_positives():
    res = simulator.run_rounds(SMALL).set_index(["attacker", "detector"])
    r = res.loc[("rooted", "v2 + graph link")]
    assert r["false_positives"] / r["legit_users"] < 0.02


def test_api_health_and_score():
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    r = client.post(
        "/score",
        json={
            "transaction_id": "t1",
            "features": {"card_txn_24h": 20, "device_new_for_card": 1, "card_txn_1h": 0},
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert "new_device_existing_card" in body["fired_rules"]
    assert body["decision"] in {"review", "allow"}


def test_api_handles_empty_features():
    client = TestClient(app)
    r = client.post("/score", json={"features": {}})
    assert r.status_code == 200
    assert r.json()["fired_rules"] == [] or isinstance(r.json()["fired_rules"], list)
