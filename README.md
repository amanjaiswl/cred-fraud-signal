# Fraud Signal Lab

This project works the way a fraud analytics engineer would: find signals in data with SQL,
turn them into rules, check that they survive later data, compare them with a model, then
play the attacker and measure what breaks.

It has two parts:

| Part | Data | Question |
|---|---|---|
| **Real data** | IEEE-CIS, 590,540 card transactions, 3.5% fraud | Which signals and models hold up over time, with labels that arrive late, against an attacker who adapts? |
| **Rewards world** | Synthetic CRED-like app: 50k users, bill payments, UPI, coins, referrals, redemptions | Can we catch organised **CRED-coin farming**, and what happens when the farmers adapt? |

Built around the CRED *Fraud Analytics Engineer* job description: SQL on large data, Python,
basic ML and deployment, an adversarial mindset, and taking an idea from analysis to a running
service.

> I have no access to CRED data or systems. The product flows (`docs/threat_model.md`) and the
> rewards world (`config/sim.yaml`) are my assumptions. Results from the synthetic world show
> *how* detection breaks, not real-world accuracy.

## Rewards world: CRED-coin farming (synthetic)

Full write-up: **[`reports/investigation.md`](reports/investigation.md)**.

Four farming variants are hidden among 50,000 users, including 2,400 legitimate power users
who look suspicious:
- **Device farms:** many accounts on shared phones or emulators collect sign-up bonuses.
- **Bill-pay ↔ UPI cycling:** pay a card bill, earn coins, get the money back over UPI.
- **Referral rings:** a hub refers fresh accounts that go quiet after the bonus.
- **Redemption dumping:** coins go into resellable vouchers shipped to a few addresses.

Features are DuckDB SQL computed at the moment each user's 21-day coin hold ends
(`sql/world/features_user.sql`), plus a link graph built from snapshots up to that time.
A test checks that no feature uses a future event.

**1. Farmers adapt and the v1 rules break. Link signals hold.**

![rules by variant](results/world/img/rules_by_variant.png)

| Attacker | Rules | Farmers caught | Farm coins held |
|---|---|---|---|
| naive | v1 (per-account) | 100% | 100% |
| adapted | v1 | **58%** | **51%** |
| adapted | v2 (+ shared payer, address, coordinated sign-ups) | 96% | 98% |

The adapted farmer uses one real device per account, waits days instead of hours before
cycling, and spreads redemptions over more addresses. The coins still have to leave through
shared payers and drop addresses, and the accounts still sign up together.

**2. A model trained *before* the attacker adapted**, with analysts reviewing the top 3% of
users:

![model comparison](results/world/img/model_comparison.png)

| Approach | PR-AUC on adapted farmers | Caught | Power users in queue |
|---|---|---|---|
| Isolation Forest (no labels) | 0.21 | 44% | 44% |
| LightGBM, per-account features | 0.84 | 85% | 20% |
| LightGBM, + link & graph features | **0.96** | **97%** | 5% |

Per-account behaviour is what the attacker controls, so the per-account model catches only
60% of adapted cyclers. Without labels, "unusual" mostly means "power user".

**3. False positives have a name.** `fast_cycle` (bill money back over UPI within 48h) flags
**12.9% of legitimate power users**, whose families pay them back, and catches 0% of adapted
cyclers. Its replacement, a 7-day window from a payer that pays 3 or more accounts, flags
5.9% of power users instead.

![rule trade-offs](results/world/img/rule_tradeoffs.png)

**4. Decision at the end of the coin hold** (thresholds set before the attack, then applied
to adapted farmers):
- **Hold coins:** 14.6 users a day at 81% precision, covering 98% of farm coins, with 2.8
  honest users a day held.
- **Step-up:** 56 a day, mostly honest users.
- **Allow:** everyone else.

Louvain communities on the link graph line up with the true rings (median purity 100%, no
community mixes farmers and power users), so enforcement can work at ring level.

**5. What adapting cost the farmer** (`results/world/attacker_economics.csv`). Device farm
accounts went from 0.11 to 1 device per account and from ₹280 to ₹4k of real bill spend per
account. Cash-out time went from about 2 days to about 17. That cost, not the rule count,
is the defence. An attacker who also rotates payers and addresses for each account beats
every link signal here. The answer to that is costlier controls: bonus vesting, device
attestation and funding-source KYC.

## Real data: IEEE-CIS card fraud

Time-ordered split: 55% train, 15% validation, 30% test (the latest transactions).
Hypotheses, thresholds and weights come from the train period only. Results are in
`results/ieee/`.

**1. Hypotheses, tested before building rules** (`hypotheses.csv`). Kept: confirmed fraud on
the same card (18x lift) or linked through the device graph (8.6x), velocity (2.3x), a new
device on an established card (1.8x). Rejected: "first time we see a card" (0.73x) and
"purchaser and recipient emails differ" (0.68x). I expected both to be risky, and the data
said no.

![lift by hypothesis](results/ieee/img/hypothesis_lift.png)

**2. Labels arrive late, and ignoring that flatters the model.** History and graph features
use only fraud labels that are at least 30 days old. With labels available instantly (a
common mistake), the same model scores PR-AUC **0.85**. With realistic delay it scores
**0.62**.

| Approach (test period) | PR-AUC | Precision @1% | Recall @1% |
|---|---|---|---|
| Rules only (YAML) | 0.16 | 45% | 13% |
| LightGBM, vendor features | 0.50 | 85% | 25% |
| + my SQL signals | 0.50 | 85% | 25% |
| + signals + delayed-label history + graph | **0.62** | **92%** | 27% |
| same, instant labels (leaky) | 0.85 | 99% | 29% |
| Isolation Forest (no labels) | 0.04 | 4% | 1% |

- My velocity and device signals add almost nothing on top of the dataset's own engineered
  counters (`C*`, `D*`). They earn their place as explanations and fast rules.
- The real gain comes from **entity history and graph links**.
- On **first-time fraud only** (an entity with no earlier fraud), the model scores PR-AUC
  0.43 and the "known fraud" rules are useless. That is the hard and honest number.
- Rolling monthly folds (months 3, 4, 5) give a stable PR-AUC of 0.61 to 0.64.

**3. Rules decay.** `velocity_1h` had 1.6x lift in month 0 and fell to **0.9x** on the test
period, worse than no rule at all. On first-time fraud it fell to 0.18x. Monthly backtests
(`rule_backtest.png`) and PSI drift (`psi_drift.csv`) are the monitoring that would catch it.

![rule backtest](results/ieee/img/rule_backtest.png)

**4. Decision policy** (thresholds from validation): **block** about 38 transactions a day at
89% precision, catching 35% of fraud, with 4.3 good customers a day blocked. Adding
**step-up** brings it to 53 a day at 81% precision and 44% recall. At entity level, 78% of
fraud value happens before the first alert, which is the argument for holding at card and
ring level rather than per transaction.

**5. Adversarial test on real fraud rows** (`adversarial.png`). The attacker copies feature
values from real good users, depending on what they can afford:

| Attacker | What they change | Model recall @1% |
|---|---|---|
| none | nothing | 0.27 |
| cheap | slows down, uses normal amounts and normal hours | 0.25 |
| medium | cheap + spoofs a known device | 0.16 |
| expensive | medium + a clean, aged identity | 0.00 |

Detection lives in the features that are expensive to fake.

**6. Ring investigations** (`results/ieee/cases/`): three device-linked rings with graph
figures, member lists and shared devices. One example is 6 card identities on a single
device, 5 of them confirmed fraud.

## Code map

| Part | Where |
|---|---|
| Threat model: 3 product flows, 10 abuse ideas ranked | `docs/threat_model.md` |
| Real-data SQL signals (point-in-time window functions, DuckDB) | `sql/signals.sql`, `sql/history.sql` |
| Real-data pipeline: history, graph, backtest, SHAP, cases, adversarial | `src/fraudlab/ieee/` |
| Rewards-world simulator, feature SQL, graph, pipeline | `src/fraudlab/world/`, `sql/world/`, `config/sim.yaml` |
| Rules as YAML (versioned v1 → v2 for the world) | `config/rules_ieee.yaml`, `config/rules_world.yaml`, `src/fraudlab/rules.py` |
| Models: LightGBM, native TreeSHAP reasons, Isolation Forest | `src/fraudlab/model.py` |
| Scoring API | `src/fraudlab/api.py`: `/score` (transaction), `/score_user` (coin hold) |
| Tests (22), including no-future-leakage checks for both datasets | `tests/` |
| First version: v1 pipeline and toy referral simulator | `src/fraudlab/pipeline.py`, `simulator.py`, `results/` |

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
make install
make world        # synthetic rewards world, ~30 s, no download -> results/world/, models/world/
make test

# real data: put train_transaction.csv and train_identity.csv from
# kaggle.com/c/ieee-fraud-detection/data into data/raw/
make ieee         # -> results/ieee/, models/ieee/

make serve        # FastAPI on :8000
```

```bash
curl -s localhost:8000/score_user -H 'content-type: application/json' -d '{
  "user_id": "u1",
  "features": {"accounts_per_device": 1, "cycle_ratio_7d": 0.7, "counterparty_shared_users": 12,
               "address_shared_users": 6, "ring_score": 9, "resellable_share": 1, "bill_count": 3}}'
```

This returns `decision` (`hold_coins` / `step_up` / `allow`), `fired_rules`, `model_score`
and the top SHAP `reasons`.

## What I would do next at CRED

- **Rewards:**
  - Vest sign-up and referral bonuses against real activity.
  - Hold coins at the end of the coin hold using a link-aware model.
  - Enforce at ring level.
  - Track each rule's precision weekly so a `fast_cycle`-style collapse shows up within days.
- **New rails:** new payment rails such as UPI scan & pay, tap-to-pay, payment-aggregator
  merchants and BNPL each add an earn path. Each needs the same threat model → signal →
  adaptive test loop before launch, not after.
- **Features:** move the batch features to a streaming feature store, and keep point-in-time
  tests like the ones here to prevent training/serving skew.
- **Attacker-costly signals:** device integrity, funding-source and payout graphs, rather
  than more thresholds.

## Limits

- IEEE-CIS is anonymised and comes from a different company and period. Nothing here says
  anything about CRED's fraud rates.
- The rewards world is mine: I wrote the attackers and the detectors, and the naive farmers
  are easy to separate by construction (PR-AUC 1.0). Only the *changes* between rows
  (naive → adapted, per-account → linked) carry the argument.
- The adapted attacker is one step of adaptation. A fully rotating attacker beats the link
  signals, as stated above.
- Rule thresholds are hand-set or tuned on one train window, not cross-validated over time.
