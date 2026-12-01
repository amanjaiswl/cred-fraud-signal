"""Simulate a CRED-like world with hidden coin farmers (SYNTHETIC).

Tables: users, devices, user_devices, cards, bill_payments, upi_txns, coin_ledger,
referrals, redemptions. Labels live only in `users` (is_farmer, variant, ring_id) and are
never used to build features.

Farming variants (level 0 = naive, level 1 = adapted to evade per-account rules):
  device_farm      many accounts on shared devices/emulators claim sign-up bonuses
                   L1: one real device per account, carrier IPs, slower, bigger bills;
                       still has to cash coins out to a few delivery addresses
  cycling          pay a card bill (earn coins), get the money back via UPI within hours
                   L1: wait 3-6 days, split returns over more counterparties, add organic spend;
                       the money still comes back from ring-controlled VPAs
  referral_ring    a hub refers many fresh accounts that make one tiny qualifying payment
                   L1: tree with small fan-out, unique devices, post-bonus organic activity;
                       the referral edges and delivery addresses remain
  redemption_dump  accumulate coins, dump them into resellable vouchers sent to a few addresses
                   L1: more addresses, mix in non-resellable items
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

DAY, HOUR = 86400, 3600
CONFIG = Path(__file__).resolve().parents[3] / "config" / "sim.yaml"
CARRIER_IPS = (10_000, 13_000)  # mobile carrier CGNAT ranges: known, shared by strangers
CATEGORY_COST = {"merch": (2000, 8000), "experience": (1000, 5000), "voucher_resellable": (500, 5000)}


def load_config(path: str | Path = CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text())


class _World:
    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.cfg, self.rng = cfg, rng
        self.end = cfg["days"] * DAY
        c = cfg["coins"]
        self.rate, self.signup_bonus, self.ref_bonus = c["per_rupee_bill"], c["signup_bonus"], c["referral_bonus"]
        self.users, self.devices, self.user_devices, self.cards = [], [], [], []
        self.bills, self.upi, self.ledger, self.referrals, self.redemptions = [], [], [], [], []
        self.paid_once: set[int] = set()
        self.referrer_of: dict[int, int] = {}
        self.balance: dict[int, float] = {}
        self._dev = self._card = self._addr = self._vpa = 0
        self._ud_seen: set[tuple] = set()
        self.carrier_ips = np.arange(*CARRIER_IPS)

    # ---- id helpers
    def device(self, emulator: bool = False) -> int:
        self._dev += 1
        model = "emulator_x86" if emulator else f"phone_{self.rng.integers(0, 400)}"
        self.devices.append((self._dev, model, int(emulator)))
        return self._dev

    def address(self) -> int:
        self._addr += 1
        return self._addr

    def vpa(self) -> int:
        self._vpa += 1
        return 1_000_000 + self._vpa

    def carrier_ip(self) -> int:
        return int(self.rng.choice(self.carrier_ips))

    # ---- events
    def link(self, u: int, d: int, ip: int, ts: float) -> None:
        if (u, d, ip) not in self._ud_seen:
            self._ud_seen.add((u, d, ip))
            self.user_devices.append((u, d, ip, ts))

    def card(self, u: int, ts: float) -> int:
        self._card += 1
        self.cards.append((self._card, u, f"bank_{self.rng.integers(0, 12)}", ts))
        return self._card

    def coin(self, u: int, ts: float, coins: float, reason: str) -> None:
        self.ledger.append((u, ts, coins, reason))
        self.balance[u] = self.balance.get(u, 0.0) + coins

    def pay(self, u: int, card: int, ts: float, amount: float, dev: int, ip: int) -> None:
        if ts > self.end:
            return
        self.link(u, dev, ip, ts)
        self.bills.append((len(self.bills) + 1, u, card, ts, round(float(amount), 2), dev, ip))
        self.coin(u, ts, amount * self.rate, "bill")
        if u not in self.paid_once:
            self.paid_once.add(u)
            self.coin(u, ts, self.signup_bonus, "signup_bonus")
            r = self.referrer_of.get(u)
            if r is not None:
                self.coin(u, ts, self.ref_bonus, "referral_bonus")
                self.coin(r, ts, self.ref_bonus, "referral_bonus")
                self.referrals.append((r, u, ts, 1))

    def transfer(self, u: int, ts: float, amount: float, direction: str, cp: int) -> None:
        if ts <= self.end:
            self.upi.append((len(self.upi) + 1, u, ts, round(float(amount), 2), direction, cp))

    def redeem(self, u: int, ts: float, category: str, address: int, coins: float | None = None) -> None:
        if ts > self.end:
            return
        bal = self.balance.get(u, 0.0)
        lo, hi = CATEGORY_COST[category]
        cost = coins if coins is not None else self.rng.uniform(lo, hi)
        cost = min(cost, bal)
        if cost < 100:
            return
        self.balance[u] = bal - cost
        self.redemptions.append((len(self.redemptions) + 1, u, ts, category, round(cost, 0), address))
        self.ledger.append((u, ts, -cost, "redeem"))


def _signups(cfg, rng, n):
    return np.sort(rng.uniform(0, cfg["signup_days"] * DAY, n))


def _legit_user(w: _World, u: int, t0: float, power: bool, home_dev: int, home_ip: int, addr: int, friends):
    rng = w.rng
    devs = [home_dev] + ([w.device()] if (power or rng.random() < 0.05) else [])
    n_cards = int(rng.integers(4, 9)) if power else int(min(3, 1 + rng.poisson(0.5)))
    amt_mu = np.log(35000 if power else 12000)
    family_cp = [w.vpa() for _ in range(2)] if (power and rng.random() < 0.35) else None
    for _ in range(n_cards):
        c = w.card(u, t0 + rng.uniform(0, 2 * DAY))
        ts = t0 + rng.uniform(1, 20) * DAY
        while ts < w.end:
            amt = float(np.clip(rng.lognormal(amt_mu, 0.9), 500, 300000))
            ip = home_ip if rng.random() < 0.6 else w.carrier_ip()
            w.pay(u, c, ts, amt, devs[int(rng.integers(0, len(devs)))], ip)
            if family_cp is not None and rng.random() < 0.5:  # family members pay their share back
                w.transfer(u, ts + rng.uniform(1, 40) * HOUR, amt * rng.uniform(0.3, 1.0), "in",
                           family_cp[int(rng.integers(0, 2))])
            ts += rng.uniform(27, 33) * DAY
    for _ in range(int(rng.poisson(30 if power else 6))):
        ts = rng.uniform(t0, w.end)
        w.transfer(u, ts, rng.lognormal(np.log(800), 1.0), "out" if rng.random() < 0.6 else "in",
                   int(friends[int(rng.integers(0, len(friends)))]))
    if rng.random() < 0.10:  # occasional salary / refund credit
        w.transfer(u, rng.uniform(t0, w.end), rng.lognormal(np.log(30000), 0.5), "in", w.vpa())
    k = int(rng.poisson(4 if power else 0.6))
    probs = [0.35, 0.25, 0.40] if power else [0.50, 0.35, 0.15]
    for _ in range(k):
        cat = str(rng.choice(["merch", "experience", "voucher_resellable"], p=probs))
        w.redeem(u, rng.uniform(t0 + 3 * DAY, w.end), cat, addr)


def _cashout(rng: np.random.Generator) -> str:
    """Adapted farmers avoid a pure resellable-voucher pattern: 30% of cash-outs are merch."""
    return "merch" if rng.random() < 0.3 else "voucher_resellable"


def _ring(w: _World, variant: str, level: int, users: list[int], t_ring: float):
    rng = w.rng
    n = len(users)
    adaptive = level >= 1
    addresses = [w.address() for _ in range(int(rng.integers(2, 5)) if adaptive else 1)]
    if variant == "redemption_dump" and adaptive:
        addresses = [w.address() for _ in range(int(rng.integers(5, 9)))]
    ring_ips = [int(rng.integers(20_000, 900_000)) for _ in range(3)]
    spread = (21 if adaptive else 3) * DAY
    # t_ring is a fraction of the signup window, so rings at either level cover the whole window
    t_ring = t_ring * (w.cfg["signup_days"] * DAY - spread)
    signups = np.sort(t_ring + rng.uniform(0, spread, n))

    if variant == "device_farm":
        pool = [w.device(emulator=rng.random() < 0.5) for _ in range(max(1, n // 8))]
        for u, t0 in zip(users, signups):
            dev = w.device() if adaptive else pool[int(rng.integers(0, len(pool)))]
            ip = w.carrier_ip() if adaptive else ring_ips[0]
            c = w.card(u, t0)
            if adaptive:
                t = t0 + rng.uniform(2, 7) * DAY
                w.pay(u, c, t, rng.uniform(1000, 3000), dev, ip)
                w.pay(u, c, t + rng.uniform(5, 10) * DAY, rng.uniform(1000, 3000), dev, w.carrier_ip())
                w.redeem(u, t0 + rng.uniform(15, 20) * DAY, _cashout(rng),
                         addresses[int(rng.integers(0, len(addresses)))], coins=1e9)
            else:
                w.pay(u, c, t0 + rng.uniform(0.2, 6) * HOUR, rng.uniform(100, 500), dev, ip)
                if rng.random() < 0.5:
                    w.redeem(u, t0 + rng.uniform(1, 3) * DAY, "voucher_resellable", addresses[0], coins=1e9)
        return signups

    if variant == "cycling":
        cps = [w.vpa() for _ in range(6 if adaptive else 2)]
        for u, t0 in zip(users, signups):
            dev = w.device()
            cards = [w.card(u, t0) for _ in range(int(rng.integers(1, 3)))]
            t = t0 + rng.uniform(0, 2) * DAY
            while t < t0 + 30 * DAY:
                amt = rng.uniform(20000, 50000)
                ip = w.carrier_ip() if adaptive else ring_ips[int(rng.integers(0, 3))]
                w.pay(u, cards[int(rng.integers(0, len(cards)))], t, amt, dev, ip)
                if adaptive:
                    back = amt * rng.uniform(0.6, 0.9)
                    for part in (0.5, 0.5):
                        w.transfer(u, t + rng.uniform(72, 144) * HOUR, back * part, "in",
                                   cps[int(rng.integers(0, len(cps)))])
                    t += rng.uniform(6, 9) * DAY
                else:
                    w.transfer(u, t + rng.uniform(2, 24) * HOUR, amt * rng.uniform(0.95, 1.0), "in",
                               cps[int(rng.integers(0, len(cps)))])
                    t += rng.uniform(3, 4) * DAY
            if adaptive:  # organic-looking spend
                for _ in range(int(rng.poisson(5))):
                    w.transfer(u, rng.uniform(t0, t0 + 30 * DAY), rng.lognormal(np.log(600), 0.8), "out", w.vpa())
            w.redeem(u, t0 + rng.uniform(10, 20) * DAY, _cashout(rng) if adaptive else "voucher_resellable",
                     addresses[int(rng.integers(0, len(addresses)))])
        return signups

    if variant == "referral_ring":
        pool = [w.device() for _ in range(max(1, n // 4))]
        hub = users[0]
        for i, (u, t0) in enumerate(zip(users, signups)):
            if i > 0:
                if adaptive:  # tree with fan-out <= 3
                    w.referrer_of[u] = users[(i - 1) // 3]
                else:  # star from the hub, or a chain
                    w.referrer_of[u] = hub if rng.random() < 0.7 else users[i - 1]
            dev = w.device() if adaptive else pool[int(rng.integers(0, len(pool)))]
            ip = w.carrier_ip() if adaptive else ring_ips[int(rng.integers(0, 2))]
            c = w.card(u, t0)
            if i == 0:
                w.pay(u, c, t0 + rng.uniform(1, 12) * HOUR, rng.uniform(3000, 8000), dev, ip)
            else:
                first = t0 + (rng.uniform(1, 4) * DAY if adaptive else rng.uniform(1, 12) * HOUR)
                w.pay(u, c, first, rng.uniform(100, 300), dev, ip)
                if adaptive:
                    for _ in range(int(rng.integers(2, 4))):
                        w.pay(u, c, first + rng.uniform(3, 15) * DAY, rng.uniform(300, 1500), dev, w.carrier_ip())
                    w.redeem(u, first + rng.uniform(12, 18) * DAY, _cashout(rng),
                             addresses[int(rng.integers(0, len(addresses)))], coins=1e9)
        w.redeem(hub, signups[-1] + rng.uniform(1, 3) * DAY, "voucher_resellable", addresses[0], coins=1e9)
        return signups

    if variant == "redemption_dump":
        for u, t0 in zip(users, signups):
            dev = w.device()
            ip = w.carrier_ip() if adaptive else ring_ips[int(rng.integers(0, 2))]
            c = w.card(u, t0)
            t = t0 + rng.uniform(0.5, 3) * DAY
            for _ in range(2):
                w.pay(u, c, t, rng.uniform(5000, 15000), dev, ip)
                t += rng.uniform(4, 8) * DAY
            for _ in range(int(rng.integers(2, 5))):
                cat = "merch" if (adaptive and rng.random() < 0.3) else "voucher_resellable"
                w.redeem(u, t0 + rng.uniform(5, 20) * DAY, cat, addresses[int(rng.integers(0, len(addresses)))],
                         coins=rng.uniform(3000, 9000))
        return signups
    raise ValueError(variant)


def simulate(cfg: dict | None = None, level: int = 0, seed: int | None = None) -> dict[str, pd.DataFrame]:
    """Return the nine tables. Same seed -> same honest population; `level` only changes farmers."""
    cfg = cfg or load_config()
    seed = cfg["seed"] if seed is None else seed
    rng = np.random.default_rng(seed)
    w = _World(cfg, rng)
    n = cfg["n_users"]
    n_farm = int(n * cfg["farmer_share"])
    n_legit = n - n_farm

    # ---- honest users
    t_legit = _signups(cfg, rng, n_legit)
    power = rng.random(n_legit) < cfg["power_user_share"]
    friends_pool = np.arange(2_000_000, 2_200_000)
    hh_dev, hh_ip, hh_addr = {}, {}, {}
    i = 0
    while i < n_legit:  # households: 2-3 consecutive users share device/IP/address
        if rng.random() < cfg["household_share"] / 2:
            size = int(rng.integers(2, 4))
            d, ip, a = w.device(), int(rng.integers(20_000, 900_000)), w.address()
            for j in range(i, min(n_legit, i + size)):
                hh_dev[j], hh_ip[j], hh_addr[j] = d, ip, a
            i += size
        else:
            i += 1
    rows = []
    for u in range(n_legit):
        rows.append((u, float(t_legit[u]), "power" if power[u] else "normal", 0, "none", -1))
    for u in range(n_legit):  # referrals among honest users (power users refer more)
        if u > 50 and rng.random() < 0.15:
            cand = rng.integers(0, u, 6)
            wts = np.where(power[cand], 10.0, 1.0)
            w.referrer_of[u] = int(cand[rng.choice(len(cand), p=wts / wts.sum())])
    for u in range(n_legit):
        d = hh_dev.get(u) or w.device()
        ip = hh_ip.get(u, int(rng.integers(20_000, 900_000)))
        a = hh_addr.get(u) or w.address()
        friends = rng.choice(friends_pool, 5)
        _legit_user(w, u, float(t_legit[u]), bool(power[u]), d, ip, a, friends)

    # ---- farmers, in rings
    lo, hi = cfg["ring_size"]
    uid = n_legit
    ring_id = 0
    for variant, share in cfg["variants"].items():
        left = int(round(n_farm * share))
        while left > 0:
            size = int(min(left, rng.integers(lo, hi + 1)))
            members = list(range(uid, uid + size))
            t_ring = rng.uniform(0, 1)  # position in the signup window; scaled inside _ring
            signups = _ring(w, variant, level, members, t_ring)
            for m, t0 in zip(members, signups):
                rows.append((m, float(t0), "farmer", 1, variant, ring_id))
            uid += size
            ring_id += 1
            left -= size

    users = pd.DataFrame(rows, columns=["user_id", "signup_ts", "segment", "is_farmer", "variant", "ring_id"])
    users["referrer_id"] = users["user_id"].map(w.referrer_of).astype("Int64")
    t = {
        "users": users,
        "devices": pd.DataFrame(w.devices, columns=["device_id", "model", "is_emulator"]),
        "user_devices": pd.DataFrame(w.user_devices, columns=["user_id", "device_id", "ip_prefix", "first_seen_ts"]),
        "cards": pd.DataFrame(w.cards, columns=["card_id", "user_id", "issuer", "added_ts"]),
        "bill_payments": pd.DataFrame(
            w.bills, columns=["payment_id", "user_id", "card_id", "ts", "amount", "device_id", "ip_prefix"]
        ),
        "upi_txns": pd.DataFrame(w.upi, columns=["txn_id", "user_id", "ts", "amount", "direction", "counterparty"]),
        "coin_ledger": pd.DataFrame(w.ledger, columns=["user_id", "ts", "coins", "reason"]),
        "referrals": pd.DataFrame(w.referrals, columns=["referrer_id", "referee_id", "ts", "bonus_paid"]),
        "redemptions": pd.DataFrame(
            w.redemptions, columns=["redemption_id", "user_id", "ts", "category", "coins", "address_id"]
        ),
    }
    return t


def save(tables: dict[str, pd.DataFrame], out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out / f"{name}.parquet", index=False)


def load(out_dir: str | Path) -> dict[str, pd.DataFrame]:
    out = Path(out_dir)
    return {p.stem: pd.read_parquet(p) for p in sorted(out.glob("*.parquet"))}
