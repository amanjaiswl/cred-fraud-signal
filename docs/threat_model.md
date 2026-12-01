# Threat model: three CRED-style flows

> **Caveat.** I have no access to CRED internals. These flows and abuse ideas are
> my own assumptions about a premium credit-card bill-payment and rewards app,
> written to show how I would reason about product risk. Treat them as hypotheses
> to validate with real data, not as facts about CRED.

Ranking = impact (money or trust lost per successful attack) x detectability
(how visible the attack is in data we already have). High impact and low
detectability means "build a signal first".

## Flow 1: Bill payment

User pays a credit card bill through the app, usually earning rewards.

| # | Abuse idea | How it works | Signals that could catch it | Impact | Detectability |
|---|---|---|---|---|---|
| 1.1 | **Stolen-card / account takeover pay-ins** | Attacker logs into a hijacked account, adds a new payment source and pays a bill they control | New device for an old account, new payment instrument right before a large payment, impossible travel | High | Medium |
| 1.2 | **Card testing** | Many tiny payments to check which stolen cards are live | Burst of small amounts per card or device, many cards per device | Medium | High |
| 1.3 | **Mule cash-out** | Pay "your own" bill with stolen funds, bill is really a mule's card, funds leave | Beneficiary card shared across many payers, fast pay-in then payout | High | Low |
| 1.4 | **Chargeback / reversal abuse** | Pay, collect rewards, then dispute the payment | Reversal rate per user, rewards redeemed before settlement completes | Medium | Medium |

## Flow 2: Rewards and coins

Users earn coins on payments and spend them on offers.

| # | Abuse idea | How it works | Signals | Impact | Detectability |
|---|---|---|---|---|---|
| 2.1 | **Coin farming via self-payments** | Cycle money through accounts the attacker owns to farm coins | Round-trip payments between linked accounts, coins earned per rupee well above the norm | Medium | Medium |
| 2.2 | **Offer abuse at scale** | One person redeems a limited offer through many fake accounts | Shared device, shared payout or delivery details, identical timing | Medium | High |
| 2.3 | **Redemption laundering** | Coins converted into resellable vouchers and sold | Redemption of resellable items soon after signup, bulk redemptions | Medium | Medium |

## Flow 3: Referrals

Existing users invite friends, and both get a reward after the friend completes a qualifying action.

| # | Abuse idea | How it works | Signals | Impact | Detectability |
|---|---|---|---|---|---|
| 3.1 | **Self-referral farm** | One person registers many accounts on a few devices, refers them all from one account | Referrer fan-out, accounts per device, reward claimed minutes after signup | Medium | High |
| 3.2 | **Adaptive ring** | Same farm, but slowed down, devices rotated, accounts cross-refer in small groups | Shared payout account or IP range linking otherwise separate accounts (graph connectivity) | Medium | Low |
| 3.3 | **Referral-for-sale** | Real users sell their referral codes to farms | Referrers with unusually high conversion and low later activity of referees | Low | Medium |

## What this repo builds from the list

1. **Flow 1, ideas 1.1 and 1.2** are tested on real transaction data (IEEE-CIS) in SQL:
   velocity, new device on an existing card, shared device across cards, amount spikes.
2. **Flow 3, ideas 3.1 and 3.2** are tested in a synthetic referral simulator
   (`src/fraudlab/simulator.py`). The attacker adapts across rounds, so I can show
   which of my rules break and which new signal (graph linking) restores detection.

Ideas 1.3, 1.4, 2.x and 3.3 are listed for completeness. They need data (beneficiary
details, settlement states, redemption logs) that no public dataset has.

## Principles used when designing detections

- **Attackers adapt.** Every rule has a known evasion. Write the evasion down, then
  test it (see the simulator).
- **Review capacity is the real constraint.** Judge rules and models by precision at
  a fixed review budget (for example the top 1% of transactions), not accuracy.
- **No leakage.** History signals use strictly earlier events. Splits are by time.
- **Prefer signals that survive adaptation.** Shared attributes (device, payout
  account, IP range) are costlier for attackers to rotate than timing or volume.
