"""Synthetic referral-abuse simulator with an attacker that adapts.

SYNTHETIC DATA. Numbers produced here show how detections behave against
adaptation; they are NOT evidence of real-world accuracy.

Product: a new user signs up (optionally with a referral code), then claims a
referral reward. Honest users: random devices, referral fan-out is small, rewards
are claimed days after signup. Attackers farm referral rewards:

  level 0 "naive"    one device, one referrer, a burst of signups, instant claims
  level 1 "evasive"  rotates devices, slows down, jittered claim delay, many referrers
                     in small groups  -> breaks device / velocity / timing rules
  level 2 "rooted"   level 1 behaviour but all accounts cash out to a few payout
                     accounts and share an IP range -> graph linking still catches it

Detector v1 uses per-account rules (device, fan-out, claim speed).
Detector v2 adds a graph rule: connected-component size over shared payout account
or IP range.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DAY = 86400


@dataclass
class SimConfig:
    n_legit: int = 20000
    n_rings: int = 25
    ring_size: int = 40
    days: int = 60
    seed: int = 0


def _legit(cfg: SimConfig, rng: np.random.Generator) -> pd.DataFrame:
    n = cfg.n_legit
    t = np.sort(rng.uniform(0, cfg.days * DAY, n))
    ids = np.arange(n)
    # ~15% come via a referral; referrers are random earlier users -> fan-out stays small
    referred = rng.random(n) < 0.15
    ref = np.where(referred, (rng.random(n) * np.arange(n)).astype(int), -1)
    ref[0] = -1
    # a few households share a device or an IP range
    device = np.where(rng.random(n) < 0.03, rng.integers(0, n // 20, n), n + ids)
    ip = np.where(rng.random(n) < 0.05, rng.integers(0, 3000, n), 10**6 + ids)
    payout = ids.copy()
    claim_delay = rng.lognormal(mean=np.log(2 * DAY), sigma=0.9, size=n)
    return pd.DataFrame(
        {
            "user_id": ids,
            "t_signup": t,
            "referrer": ref,
            "device": device,
            "ip_range": ip,
            "payout": payout,
            "claim_delay": claim_delay,
            "is_abuse": 0,
        }
    )


def _ring(level: int, ring_idx: int, start_id: int, cfg: SimConfig, rng: np.random.Generator):
    n = cfg.ring_size
    ids = np.arange(start_id, start_id + n)
    t0 = rng.uniform(0, (cfg.days - 20) * DAY)
    base_dev = 5 * 10**6 + ring_idx * 1000
    base_ip = 6 * 10**6 + ring_idx * 1000
    base_payout = 7 * 10**6 + ring_idx * 10

    if level == 0:
        t = t0 + np.sort(rng.uniform(0, 2 * 3600, n))  # burst within 2 hours
        ref = np.full(n, ids[0])  # all referred by one account
        device = np.full(n, base_dev)  # one device
        ip = np.full(n, base_ip)
        payout = np.full(n, base_payout)
        delay = rng.uniform(30, 300, n)  # claim within minutes
    else:
        t = t0 + np.sort(rng.uniform(0, 14 * DAY, n))  # spread over 2 weeks
        # groups of ~3: small fan-out per referrer
        ref = np.array([ids[(i // 3) * 3] if i % 3 else -1 for i in range(n)])
        device = base_dev + rng.permutation(n)  # a fresh device each time
        delay = rng.lognormal(mean=np.log(2 * DAY), sigma=0.9, size=n)  # look human
        if level == 1:
            ip = base_ip + rng.permutation(n)  # also rotates IP and payout
            payout = base_payout + rng.permutation(n)
        else:  # level 2: cannot rotate the money trail cheaply
            ip = base_ip + rng.integers(0, 3, n)  # same small IP range
            payout = base_payout + rng.integers(0, 2, n)  # two cash-out accounts
    return pd.DataFrame(
        {
            "user_id": ids,
            "t_signup": t,
            "referrer": ref,
            "device": device,
            "ip_range": ip,
            "payout": payout,
            "claim_delay": delay,
            "is_abuse": 1,
        }
    )


def simulate(level: int, cfg: SimConfig | None = None) -> pd.DataFrame:
    """Honest users plus `n_rings` attacker rings at the given adaptation level."""
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed + 1000 * level)
    parts = [_legit(cfg, rng)]
    nxt = cfg.n_legit
    for k in range(cfg.n_rings):
        r = _ring(level, k, nxt, cfg, rng)
        parts.append(r)
        nxt += len(r)
    df = pd.concat(parts, ignore_index=True).sort_values("t_signup").reset_index(drop=True)
    return df


# ---------------------------------------------------------------- detection signals
def _component_sizes(df: pd.DataFrame) -> np.ndarray:
    """Connected-component size of each account, linking accounts that share a
    payout account OR an IP range (union-find)."""
    n = len(df)
    parent = np.arange(n)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for col in ("payout", "ip_range"):
        first: dict = {}
        for i, v in enumerate(df[col].to_numpy()):
            if v in first:
                union(i, first[v])
            else:
                first[v] = i
    roots = np.array([find(i) for i in range(n)])
    sizes = pd.Series(roots).map(pd.Series(roots).value_counts()).to_numpy()
    return sizes


def add_signals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["claim_time"] = df["t_signup"] + df["claim_delay"]
    # accounts on the same device (whole dataset; this is a batch detector)
    df["device_accounts"] = df.groupby("device")["user_id"].transform("size")
    # referrals made by the same referrer within 24h of this signup
    ref = df[df["referrer"] >= 0][["referrer", "t_signup"]].sort_values("t_signup")
    fan = pd.Series(0, index=df.index, dtype=float)
    if len(ref):
        counts = []
        for _, g in ref.groupby("referrer"):
            ts = g["t_signup"].to_numpy()
            lo = np.searchsorted(ts, ts - DAY, side="left")
            counts.append(pd.Series(np.arange(len(ts)) - lo + 1, index=g.index))
        fan.loc[ref.index] = pd.concat(counts)
    df["referrer_fanout_24h"] = fan
    df["component_size"] = _component_sizes(df)
    return df


RULES_V1 = {
    "shared_device": lambda d: d["device_accounts"] >= 4,
    "referrer_fanout": lambda d: d["referrer_fanout_24h"] >= 5,
    "instant_claim": lambda d: d["claim_delay"] < 600,
}
RULES_V2 = {**RULES_V1, "linked_accounts": lambda d: d["component_size"] >= 8}


def flag(df: pd.DataFrame, rules: dict) -> pd.Series:
    out = pd.Series(False, index=df.index)
    for fn in rules.values():
        out |= fn(df).astype(bool)
    return out


def run_rounds(cfg: SimConfig | None = None) -> pd.DataFrame:
    """Attacker level x detector version -> recall and precision."""
    rows = []
    for level, name in enumerate(["naive", "evasive", "rooted"]):
        df = add_signals(simulate(level, cfg))
        for det_name, rules in (("v1 per-account", RULES_V1), ("v2 + graph link", RULES_V2)):
            f = flag(df, rules)
            tp = int((f & (df["is_abuse"] == 1)).sum())
            fp = int((f & (df["is_abuse"] == 0)).sum())
            rows.append(
                {
                    "attacker": name,
                    "detector": det_name,
                    "recall": tp / max(1, int(df["is_abuse"].sum())),
                    "precision": tp / max(1, tp + fp),
                    "false_positives": fp,
                    "legit_users": int((df["is_abuse"] == 0).sum()),
                }
            )
    return pd.DataFrame(rows)
