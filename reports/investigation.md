# Investigation: CRED-coin farming (synthetic world)

> Everything here runs on a **simulated** CRED-like world (`src/fraudlab/world/`,
> `config/sim.yaml`). I designed both the farmers and the detectors, so this tests my
> reasoning about how detection breaks, not real-world accuracy. Real-data results are in the
> README (IEEE-CIS). All numbers below come from `make world` (`results/world/`).

## Setup

- **World:** 50,000 users over 90 days, sign-ups spread over days 0 to 69. 2,400 legitimate
  *power users* (many cards, family members paying them back over UPI, frequent
  redemptions) and households that share a device and IP. 1,249 farmers (2.5%) in 51 rings
  of 8 to 40 accounts.
- **Tables:** users, devices, user_devices, cards, bill_payments (170k), upi_txns (363k),
  coin_ledger (273k), referrals, redemptions.
- **Coin model (assumed):** 1 coin per rupee of card bill, a 1,000-coin sign-up bonus,
  1,000 coins each to referrer and referee, and a cost to CRED of ₹0.02 per coin.
- **When we decide:** each user is scored when their 21-day **coin hold** ends. Every feature
  (`sql/world/features_user.sql`, `src/fraudlab/world/graph.py`) uses only events up to that
  moment, including other users' events. A test removes all events after day 40 and checks
  that no feature of a user scored by day 40 changes.
- **Split by sign-up time:** train before day 35, validation days 35 to 45, test from day 45
  onward (17,521 users, 415 of them farmers).
- **Two attacker levels, same honest users** (only farmer behaviour changes):
  - *Naive:* the attacker before any defence existed.
  - *Adapted:* an attacker who has learned the v1 rules and works around them.

## Per-variant findings

Median values in the test period. The rule names are in `config/rules_world.yaml`.

### 1. Device-farm multi-accounting

| | honest normal | power user | naive farm | adapted farm |
|---|---|---|---|---|
| accounts per device | 1 | 1 | **10** | 1 |
| emulator | 0 | 0 | **1** | 0 |
| hours from sign-up to first coins | 203 | 73 | **3** | 108 |
| bonus share of coins | 0.06 | 0.00 | **0.78** | 0.20 |
| accounts sharing my delivery address | 0 | 1 | 0 | **7** |

- **Hypothesis:** one operator runs many accounts on a few phones or emulators to collect
  sign-up bonuses.
- **Evidence:** in the train period, every account on a device shared by 4 or more accounts
  is a farmer (39x lift, 1.0% of users), and so is every emulator account.
- **v1 rules:** `device_farm`, `emulator`, `bonus_hunter`. These catch 100% of the naive
  farm at 0% power-user false positives.
- **How the attacker evades:** one real device per account (devices per account rises from
  0.11 to 1.0), carrier IPs, waiting 2 to 7 days, and two real bills of ₹1 to 3k each. v1
  recall falls to **71%**.
- **What still holds:** the coins have to leave somewhere. Redemptions go to 2 to 4
  addresses per ring, so `shared_delivery` and `coordinated_ring` bring recall back to
  **95%**.
- **Cost to the attacker:** about ₹4k of real bill spend per account instead of ₹280, a
  device per account, and about 17 days to cash out instead of 2.

### 2. Bill-pay ↔ UPI cycling

| | normal | power | naive | adapted |
|---|---|---|---|---|
| bill ₹ returned via UPI within 48h | 0 | 0.02 | **0.97** | 0 |
| returned within 7 days | 0 | 0.07 | 1.00 | **0.66** |
| accounts receiving from the same payer | 1 | 1 | **35** | **18** |

- **Hypothesis:** pay a card bill to earn coins, have the money sent back over UPI, repeat.
  The coins are earned on money that never really leaves.
- **v1 rule:** `fast_cycle` (50% or more of bill money back within 48h) catches 100% of the
  naive ring. **It also flags 12.9% of legitimate power users**, because families really do
  pay each other back. That is the most expensive false positive in this world.
- **How the attacker evades:** wait 3 to 6 days, return only 60 to 90%, split the money over
  more payer VPAs, add some small UPI spending. `fast_cycle` falls to **0%** recall on
  cycling and keeps all its power-user false positives. v1 recall on cycling is 50%, and
  only because of the resellable-voucher rule.
- **What still holds:** the ring's payer VPAs each send money to **18 accounts**, while a
  family payer sends to one. `slow_cycle_shared_payer` (7-day window plus a shared payer)
  flags 5.9% of power users instead of 12.9%, and the v2 rule set as a whole catches 100%.
- **Recommendation:** retire `fast_cycle`. The 48h window measures something the attacker
  controls (timing). The payer graph measures something that is expensive to change
  (owning many VPAs with KYC).

### 3. Referral rings

| | normal | naive | adapted |
|---|---|---|---|
| my referrer's fan-out | 0 | **14** | 3 |
| bills after the qualifying one | 0 | **0** | 2 |
| accounts sharing my device | 1 | 5 | 1 |
| linked accounts signed up within 7 days of me | 0 | 26 | **11** |

- **Hypothesis:** a hub refers many fresh accounts, each makes one tiny payment to unlock
  the bonus, then goes quiet.
- **v1 rules:** `dormant_referee`, `bonus_hunter`, `device_farm`.
- **How the attacker evades:** a referral tree with fan-out of 3 or less, unique devices, a
  few organic-looking payments after the bonus. v1 recall falls to **61%**.
- **What still holds:** the referral edges themselves. A tree of 30 accounts is still one
  connected component, and they all signed up within three weeks (`coordinated_ring`).
  v2 catches **97%**.

### 4. Redemption dumping

- **Hypothesis:** farms turn coins into resellable vouchers shipped to a few drop addresses.
- **Naive:** 100% resellable and 31 accounts per address. `resellable_dump` catches all of
  them.
- **How the attacker evades:** 5 to 8 addresses and 30% non-resellable items. v1 recall
  falls to **43%**.
- **What still holds:** 12 accounts still share each address, and `shared_delivery` brings
  v2 back to **96%**. Addresses were never shared by more than a household in the honest
  population.

## All rules together, test period

| Attacker | Rules | Farmers caught | Alert precision | Farm coins held | Power users flagged |
|---|---|---|---|---|---|
| naive | v1 | 100% | 48% | 100% | 12.9% |
| adapted | v1 | **58%** | 28% | **51%** | 12.9% |
| adapted | v2 | 96% | 36% | 98% | 15.5% |

Alert precision is low because of `fast_cycle` and `bonus_hunter` false positives. Rules work
better as model inputs and explanations than as automatic blocks (next section).

## Model trained before the attacker adapted

All models are LightGBM on the train period with naive farmers, then scored on the test period
with adapted farmers. "Caught" means caught when analysts review the top 3% of users
(~22 a day).

| Approach | PR-AUC naive | PR-AUC adapted | Caught (adapted) | Power users in review queue |
|---|---|---|---|---|
| Isolation Forest (no labels) | 0.21 | 0.21 | 44% | **44%** |
| Model: per-account features | 1.00 | 0.84 | 85% | 20% |
| Model: + link & graph features | 1.00 | **0.96** | **97%** | 5% |
| Rules v2, weighted | 1.00 | 0.94 | 96% | 7% |
| Model retrained on adapted labels | n/a | 1.00 | 100% | 4% |

- **Link features are what generalise to the adapted attacker.** Per-account behaviour
  (timing, bonus share, cycle ratios) is what the attacker controls, so the per-account
  model loses 15 points of recall and only catches 60% of adapted cyclers.
- **The unsupervised baseline mostly finds power users.** Unusual is not the same as
  fraudulent. 44% of power users land in its review queue.
- **The naive world is too easy** (PR-AUC 1.0). That is a property of my simulator, which
  makes naive farms extreme. Only the comparisons between rows mean anything.

## Decision policy (adapted attacker, thresholds set before it adapted)

Thresholds were chosen on the naive validation period: **hold coins** where validation
precision is 90% or more, **step-up** (KYC re-check or device attestation) for the next 3%,
and **allow** the rest.

| Action | Users per day | Farmers | Honest users | Power users | Farm coins covered |
|---|---|---|---|---|---|
| hold coins | 14.6 | 283 | 67 | 0 | 98% |
| step-up | 55.8 | 15 | 1,325 | 320 | 1.4% |
| allow | 655 | 6 | 15,714 | 547 | 0.6% |

Holding coins at the end of the coin hold freezes 98% of the farm's coins and holds about
2.8 honest users a day. The step-up band is mostly honest users, about a third of all power
users in the period, so it should be friction they barely notice (one-tap device check), not
a block.

## Graph: do communities line up with rings?

Louvain on the full-period link graph (shared devices, non-carrier IPs, delivery addresses,
large UPI payers, referral edges; attribute values shared by more than 15 users are dropped
as noise):
- **Naive world:** 115 communities of 5 or more users. 94 are farmer-majority, with median
  farmer share 100%. No community mixes farmers and power users.
- **Adapted world:** 126 communities, 105 farmer-majority, median farmer share 100%.

The adapted attacker split each ring across more devices and addresses but did not break the
ring apart. Investigators can act at **ring level**: one confirmed account leads to the rest
of its community.

## What would beat this, and what to do next

1. **A level-2 attacker** who rotates delivery addresses (a new drop for each account),
   rents fresh payer VPAs, and spreads sign-ups over months breaks every link feature here.
   The earlier simulator (`src/fraudlab/simulator.py`) shows that end state: 0% recall when
   every identifier rotates. The defence then has to come from things that cost the attacker
   money for each account: device integrity (Play Integrity / App Attest), funding-source
   KYC, and coin vesting.
2. **Controls, cheapest first:**
   - Vest sign-up and referral bonuses: release them over 30 to 60 days of real bill
     activity, not on the first payment.
   - Hold coins at the end of the coin hold using the model above, and add friction at
     redemption for addresses shared by 3 or more accounts.
   - Enforce at ring level: when one account is confirmed, review its Louvain community.
   - Device binding and emulator or root checks at sign-up.
   - Cap coins earned on bill amounts that come back over UPI within N days.
3. **Monitoring:** track each rule's precision every week. `fast_cycle` would have shown up as
   "alerts steady, precision collapsed" in the first week after the attacker adapted. That
   is the same decay `velocity_1h` showed on real data.
