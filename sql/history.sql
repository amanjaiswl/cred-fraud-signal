-- "Known-bad history" features with a realistic LABEL DELAY.
-- A fraud label (chargeback) only becomes usable `end_s` seconds after the transaction.
-- So for a row at time t we may only count labels of rows with TransactionDT <= t - delay.
-- With delay = 0 we still exclude the current row (label "known instantly" = naive/leaky setup).
-- Input: table `h` with TransactionID, TransactionDT, isFraud, card_key, device_fp.
SELECT
    TransactionID,
    coalesce(sum(isFraud) OVER wc, 0)  AS card_known_fraud,
    coalesce(count(*) OVER wc, 0)      AS card_matured_txn,
    CASE WHEN device_fp IS NULL THEN NULL
         ELSE coalesce(sum(isFraud) OVER wd, 0) END AS device_known_fraud,
    CASE WHEN device_fp IS NULL THEN NULL
         ELSE coalesce(count(*) OVER wd, 0) END AS device_matured_txn
FROM h
WINDOW
    wc AS (PARTITION BY card_key ORDER BY TransactionDT
           RANGE BETWEEN UNBOUNDED PRECEDING AND {end_s} PRECEDING),
    wd AS (PARTITION BY device_fp ORDER BY TransactionDT
           RANGE BETWEEN UNBOUNDED PRECEDING AND {end_s} PRECEDING)
