"""Smoke test for the scoring API using the trained model (run after `make run`)."""

from fastapi.testclient import TestClient

from fraudlab.api import app

c = TestClient(app)
print(c.get("/health").json())
print(
    c.post(
        "/score",
        json={
            "transaction_id": "t1",
            "features": {
                "TransactionAmt": 42.0,
                "ProductCD": "W",
                "card4": "visa",
                "card_txn_1h": 4,
                "card_txn_24h": 12,
                "device_new_for_card": 1,
                "device_distinct_cards": 2,
            },
        },
    ).json()
)
