"""Run the user-level feature SQL (sql/world/features_user.sql) over the simulated tables."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

SQL = Path(__file__).resolve().parents[3] / "sql" / "world" / "features_user.sql"
DAY = 86400

FEATURES = [
    "accounts_per_device",
    "accounts_per_ip",
    "emulator",
    "devices",
    "bill_count",
    "bill_amount",
    "cards_used",
    "bill_days",
    "bills_after_first",
    "first_earn_age_h",
    "coins_earned",
    "bonus_share",
    "coins_per_rupee",
    "upi_in_count",
    "upi_out_count",
    "upi_in_counterparties",
    "cycle_ratio_48h",
    "cycle_ratio_7d",
    "counterparty_shared_users",
    "referral_fanout",
    "was_referred",
    "referrer_fanout",
    "redemptions",
    "coins_redeemed",
    "resellable_share",
    "earn_to_redeem_h",
    "address_shared_users",
]
# features describing links to OTHER accounts (shared device/IP/counterparty/address/referrals)
SHARED = [
    "accounts_per_device",
    "accounts_per_ip",
    "counterparty_shared_users",
    "address_shared_users",
    "referral_fanout",
    "referrer_fanout",
]


def user_features(tables: dict[str, pd.DataFrame], observe_days: float = 21) -> pd.DataFrame:
    con = duckdb.connect()
    try:
        for name, df in tables.items():
            con.register(name, df)
        out = con.execute(SQL.read_text().format(obs=int(observe_days * DAY))).df()
    finally:
        con.close()
    labels = tables["users"][["user_id", "segment", "is_farmer", "variant", "ring_id"]]
    return out.merge(labels, on="user_id", how="left", validate="one_to_one")
