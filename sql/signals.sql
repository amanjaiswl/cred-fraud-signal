-- Point-in-time signals for IEEE-CIS style transactions.
-- Every history-based signal only looks at rows STRICTLY EARLIER in time
-- (RANGE ... AND 1 PRECEDING), so there is no label or future leakage.
-- Input: table `txn` (transaction + identity columns, TransactionDT in seconds).
WITH base AS (
    SELECT
        TransactionID,
        TransactionDT,
        TransactionAmt,
        addr1,
        P_emaildomain,
        R_emaildomain,
        -- IEEE-CIS has no card id. card1..6 + billing address + the day the card was
        -- first seen (TransactionDT/86400 - D1) is the standard entity proxy.
        concat_ws('_', card1, card2, card3, card4, card5, card6, addr1,
                  CAST(floor(TransactionDT / 86400 - D1) AS BIGINT)) AS card_key,
        -- Device fingerprint: DeviceInfo alone is too generic ("Windows", "iOS Device").
        nullif(concat_ws('|', DeviceType, DeviceInfo, id_30, id_31, id_33), '') AS DeviceInfo
    FROM txn
),
s1 AS (
    SELECT
        *,
        -- first time this (device, card) pair is ever seen
        CASE WHEN DeviceInfo IS NULL THEN NULL
             ELSE (row_number() OVER (
                       PARTITION BY DeviceInfo, card_key
                       ORDER BY TransactionDT, TransactionID) = 1)::INT
        END AS is_first_device_card_pair
    FROM base
),
s2 AS (
    SELECT
        *,
        count(*) OVER w1h  AS card_txn_1h,
        count(*) OVER w24h AS card_txn_24h,
        count(*) OVER wall AS card_prior_txn,
        avg(TransactionAmt) OVER wall AS card_prior_avg_amt,
        coalesce(sum((TransactionAmt < 5)::INT) OVER w24h, 0) AS card_small_24h,
        count(*) OVER (PARTITION BY card_key, DeviceInfo
                       ORDER BY TransactionDT
                       RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS dev_card_prior,
        -- distinct cards seen on this device up to and including this row
        sum(is_first_device_card_pair) OVER (
            PARTITION BY DeviceInfo
            ORDER BY TransactionDT, TransactionID
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS device_distinct_cards
    FROM s1
    WINDOW
        w1h  AS (PARTITION BY card_key ORDER BY TransactionDT
                 RANGE BETWEEN 3600 PRECEDING AND 1 PRECEDING),
        w24h AS (PARTITION BY card_key ORDER BY TransactionDT
                 RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING),
        wall AS (PARTITION BY card_key ORDER BY TransactionDT
                 RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
)
SELECT
    TransactionID,
    card_key,
    DeviceInfo AS device_fp,
    card_txn_1h,
    card_txn_24h,
    card_prior_txn,
    (card_prior_txn = 0)::INT AS card_first_seen,
    card_small_24h,
    CASE WHEN card_prior_avg_amt > 0 THEN TransactionAmt / card_prior_avg_amt END AS amt_ratio,
    (DeviceInfo IS NOT NULL AND dev_card_prior = 0 AND card_prior_txn > 0)::INT
        AS device_new_for_card,
    device_distinct_cards,
    (P_emaildomain IS NOT NULL AND R_emaildomain IS NOT NULL
        AND P_emaildomain <> R_emaildomain)::INT AS email_mismatch,
    CAST(floor(TransactionDT / 3600) AS BIGINT) % 24 AS hour_of_day
FROM s2
