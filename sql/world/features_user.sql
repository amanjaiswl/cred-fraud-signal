-- One row per user, computed AS OF the user's scoring time (signup + {obs} seconds).
-- Every event used, including other users' events in cross-user counts, happened at or
-- before that time, so the features are available when the coin hold ends.
WITH u AS (
    SELECT user_id, signup_ts, signup_ts + {obs} AS cutoff, referrer_id FROM users
),
ud AS (
    SELECT x.user_id, x.device_id, x.ip_prefix, u.cutoff
    FROM user_devices x JOIN u USING (user_id)
    WHERE x.first_seen_ts <= u.cutoff
),
-- how many accounts have used the same device / IP (as of my cutoff)
dev_share AS (
    SELECT user_id, max(n) AS accounts_per_device FROM (
        SELECT a.user_id, a.device_id, count(DISTINCT b.user_id) AS n
        FROM (SELECT DISTINCT user_id, device_id, cutoff FROM ud) a
        JOIN user_devices b ON b.device_id = a.device_id AND b.first_seen_ts <= a.cutoff
        GROUP BY 1, 2) GROUP BY 1
),
ip_share AS (
    SELECT user_id, max(n) AS accounts_per_ip FROM (
        SELECT a.user_id, a.ip_prefix, count(DISTINCT b.user_id) AS n
        FROM (SELECT DISTINCT user_id, ip_prefix, cutoff FROM ud) a
        JOIN user_devices b ON b.ip_prefix = a.ip_prefix AND b.first_seen_ts <= a.cutoff
        GROUP BY 1, 2) GROUP BY 1
),
emu AS (
    SELECT ud.user_id, max(d.is_emulator) AS emulator, count(DISTINCT ud.device_id) AS devices
    FROM ud JOIN devices d USING (device_id) GROUP BY 1
),
bills AS (
    SELECT b.* FROM bill_payments b JOIN u USING (user_id) WHERE b.ts <= u.cutoff
),
bill_agg AS (
    SELECT user_id, count(*) AS bill_count, sum(amount) AS bill_amount,
           min(ts) AS first_bill_ts, count(DISTINCT card_id) AS cards_used,
           count(DISTINCT floor(ts / 86400)) AS bill_days
    FROM bills GROUP BY 1
),
coins AS (
    SELECT c.user_id,
           sum(CASE WHEN c.coins > 0 THEN c.coins END) AS coins_earned,
           sum(CASE WHEN c.reason IN ('signup_bonus', 'referral_bonus') THEN c.coins END) AS bonus_coins,
           min(CASE WHEN c.coins > 0 THEN c.ts END) AS first_earn_ts
    FROM coin_ledger c JOIN u USING (user_id) WHERE c.ts <= u.cutoff GROUP BY 1
),
upi AS (
    SELECT t.*, u.cutoff FROM upi_txns t JOIN u USING (user_id) WHERE t.ts <= u.cutoff
),
upi_agg AS (
    SELECT user_id,
           count(*) FILTER (WHERE direction = 'in')  AS upi_in_count,
           count(*) FILTER (WHERE direction = 'out') AS upi_out_count,
           count(DISTINCT counterparty) FILTER (WHERE direction = 'in') AS upi_in_counterparties
    FROM upi GROUP BY 1
),
-- money that comes back via UPI shortly after a bill payment
cyc AS (
    SELECT b.user_id, b.payment_id, b.amount,
           coalesce(sum(i.amount) FILTER (WHERE i.ts <= b.ts + 172800), 0) AS back_48h,
           coalesce(sum(i.amount), 0) AS back_7d
    FROM bills b
    LEFT JOIN upi i ON i.user_id = b.user_id AND i.direction = 'in'
                   AND i.ts > b.ts AND i.ts <= b.ts + 604800
    GROUP BY 1, 2, 3
),
cyc_agg AS (
    SELECT user_id,
           sum(least(back_48h, amount)) / sum(amount) AS cycle_ratio_48h,
           sum(least(back_7d, amount)) / sum(amount)  AS cycle_ratio_7d
    FROM cyc GROUP BY 1
),
-- how many other accounts receive money from the same UPI counterparty (as of my cutoff)
cp_share AS (
    SELECT user_id, max(n) AS counterparty_shared_users FROM (
        SELECT a.user_id, a.counterparty, count(DISTINCT b.user_id) AS n
        FROM (SELECT DISTINCT user_id, counterparty, cutoff FROM upi WHERE direction = 'in') a
        JOIN upi_txns b ON b.counterparty = a.counterparty AND b.direction = 'in' AND b.ts <= a.cutoff
        GROUP BY 1, 2) GROUP BY 1
),
ref_out AS (
    SELECT u.user_id, count(r.referee_id) AS referral_fanout
    FROM u JOIN referrals r ON r.referrer_id = u.user_id AND r.ts <= u.cutoff GROUP BY 1
),
ref_parent AS (
    SELECT u.user_id, count(r.referee_id) AS referrer_fanout
    FROM u JOIN referrals r ON r.referrer_id = u.referrer_id AND r.ts <= u.cutoff GROUP BY 1
),
red AS (
    SELECT r.*, u.cutoff FROM redemptions r JOIN u USING (user_id) WHERE r.ts <= u.cutoff
),
red_agg AS (
    SELECT user_id, count(*) AS redemptions, sum(coins) AS coins_redeemed,
           sum(coins) FILTER (WHERE category = 'voucher_resellable') / sum(coins) AS resellable_share,
           min(ts) AS first_redeem_ts
    FROM red GROUP BY 1
),
addr_share AS (
    SELECT user_id, max(n) AS address_shared_users FROM (
        SELECT a.user_id, a.address_id, count(DISTINCT b.user_id) AS n
        FROM (SELECT DISTINCT user_id, address_id, cutoff FROM red) a
        JOIN redemptions b ON b.address_id = a.address_id AND b.ts <= a.cutoff
        GROUP BY 1, 2) GROUP BY 1
)
SELECT
    u.user_id,
    u.signup_ts,
    u.cutoff AS score_ts,
    coalesce(dev_share.accounts_per_device, 0)           AS accounts_per_device,
    coalesce(ip_share.accounts_per_ip, 0)                AS accounts_per_ip,
    coalesce(emu.emulator, 0)                            AS emulator,
    coalesce(emu.devices, 0)                             AS devices,
    coalesce(bill_agg.bill_count, 0)                     AS bill_count,
    coalesce(bill_agg.bill_amount, 0)                    AS bill_amount,
    coalesce(bill_agg.cards_used, 0)                     AS cards_used,
    coalesce(bill_agg.bill_days, 0)                      AS bill_days,
    greatest(coalesce(bill_agg.bill_count, 0) - 1, 0)    AS bills_after_first,
    (coins.first_earn_ts - u.signup_ts) / 3600.0         AS first_earn_age_h,
    coalesce(coins.coins_earned, 0)                      AS coins_earned,
    coalesce(coins.bonus_coins, 0) / nullif(coins.coins_earned, 0) AS bonus_share,
    coins.coins_earned / nullif(bill_agg.bill_amount, 0) AS coins_per_rupee,
    coalesce(upi_agg.upi_in_count, 0)                    AS upi_in_count,
    coalesce(upi_agg.upi_out_count, 0)                   AS upi_out_count,
    coalesce(upi_agg.upi_in_counterparties, 0)           AS upi_in_counterparties,
    coalesce(cyc_agg.cycle_ratio_48h, 0)                 AS cycle_ratio_48h,
    coalesce(cyc_agg.cycle_ratio_7d, 0)                  AS cycle_ratio_7d,
    coalesce(cp_share.counterparty_shared_users, 0)      AS counterparty_shared_users,
    coalesce(ref_out.referral_fanout, 0)                 AS referral_fanout,
    (u.referrer_id IS NOT NULL)::INT                     AS was_referred,
    coalesce(ref_parent.referrer_fanout, 0)              AS referrer_fanout,
    coalesce(red_agg.redemptions, 0)                     AS redemptions,
    coalesce(red_agg.coins_redeemed, 0)                  AS coins_redeemed,
    coalesce(red_agg.resellable_share, 0)                AS resellable_share,
    (red_agg.first_redeem_ts - coins.first_earn_ts) / 3600.0 AS earn_to_redeem_h,
    coalesce(addr_share.address_shared_users, 0)         AS address_shared_users
FROM u
LEFT JOIN dev_share USING (user_id)
LEFT JOIN ip_share USING (user_id)
LEFT JOIN emu USING (user_id)
LEFT JOIN bill_agg USING (user_id)
LEFT JOIN coins USING (user_id)
LEFT JOIN upi_agg USING (user_id)
LEFT JOIN cyc_agg USING (user_id)
LEFT JOIN cp_share USING (user_id)
LEFT JOIN ref_out USING (user_id)
LEFT JOIN ref_parent USING (user_id)
LEFT JOIN red_agg USING (user_id)
LEFT JOIN addr_share USING (user_id)
ORDER BY u.user_id
