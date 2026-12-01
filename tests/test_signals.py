import numpy as np
import pandas as pd

from fraudlab import signals


def test_one_row_per_transaction(txn):
    out = signals.compute_signals(txn)
    assert len(out) == len(txn)
    assert out["TransactionID"].is_unique


def test_first_transaction_has_no_history(txn):
    out = signals.compute_signals(txn)
    first = out.sort_values("TransactionDT").iloc[0]
    assert first["card_prior_txn"] == 0
    assert first["card_txn_1h"] == 0
    assert first["card_first_seen"] == 1


def test_velocity_counts_only_the_past(txn):
    out = signals.compute_signals(txn)
    burst = out[out["DeviceInfo"] == "evil_device"].sort_values("TransactionDT")
    # k-th txn of a 60s-spaced burst has seen exactly k earlier txns within the hour
    assert list(burst["card_txn_1h"] - burst["card_txn_1h"].iloc[0]) == list(range(len(burst)))


def test_no_future_leakage(txn):
    """Dropping future rows must not change any earlier row's signals."""
    full = signals.compute_signals(txn).set_index("TransactionID")
    cutoff = txn["TransactionDT"].quantile(0.5)
    part = signals.compute_signals(txn[txn["TransactionDT"] <= cutoff]).set_index("TransactionID")
    cols = [c for c in signals.SIGNAL_COLUMNS if c != "device_distinct_cards"]
    pd.testing.assert_frame_equal(
        full.loc[part.index, cols], part[cols], check_dtype=False, check_exact=False
    )
    # device_distinct_cards is a running count, also past-only
    assert (full.loc[part.index, "device_distinct_cards"] == part["device_distinct_cards"]).all()


def test_new_device_flag(txn):
    out = signals.compute_signals(txn)
    evil = out[out["DeviceInfo"] == "evil_device"].sort_values("TransactionDT")
    assert evil["device_new_for_card"].iloc[0] == 1
    assert evil["device_new_for_card"].iloc[1] == 0  # second use is no longer new


def test_small_amount_signal_is_not_null(txn):
    out = signals.compute_signals(txn)
    assert out["card_small_24h"].notna().all()
    assert out["amt_ratio"].dropna().ge(0).all()
    assert np.isfinite(out["hour_of_day"]).all()
