"""User link graph for the rewards world (SYNTHETIC).

Users are linked through shared devices, IP prefixes, delivery addresses, UPI counterparties
(money received from the same VPA) and referral edges. Each link has the time it was first
observed; a user's graph features use only links observed before their scoring time
(daily snapshots). Attribute values shared by more than `cap` users are ignored as noise
(e.g. a mobile carrier's NAT IP).

Features:
  comp_users     size of my connected component
  ring_score     users in my component who signed up within 7 days of me (coordinated onboarding)
  link_types     how many different link types hold my component together
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .simulate import CARRIER_IPS

DAY = 86400
BIG_TRANSFER = 5000  # only money received in sizeable amounts links accounts (not friends' small UPI)
GRAPH_FEATURES = ["comp_users", "ring_score", "link_types"]


def associations(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """(user_id, node, ts): the time a user first touched a shared attribute."""
    ud = t["user_devices"]
    # Carrier NAT ranges are public knowledge and link strangers, so they are not graph links.
    ip = ud[(ud["ip_prefix"] < CARRIER_IPS[0]) | (ud["ip_prefix"] >= CARRIER_IPS[1])]
    parts = [
        pd.DataFrame({"user_id": ud["user_id"], "node": "d:" + ud["device_id"].astype(str), "ts": ud["first_seen_ts"]}),
        pd.DataFrame({"user_id": ip["user_id"], "node": "i:" + ip["ip_prefix"].astype(str), "ts": ip["first_seen_ts"]}),
    ]
    r = t["redemptions"]
    parts.append(pd.DataFrame({"user_id": r["user_id"], "node": "a:" + r["address_id"].astype(str), "ts": r["ts"]}))
    up = t["upi_txns"][(t["upi_txns"]["direction"] == "in") & (t["upi_txns"]["amount"] >= BIG_TRANSFER)]
    parts.append(pd.DataFrame({"user_id": up["user_id"], "node": "p:" + up["counterparty"].astype(str), "ts": up["ts"]}))
    ref = t["referrals"]
    for col in ("referrer_id", "referee_id"):
        parts.append(pd.DataFrame({"user_id": ref[col], "node": "r:" + ref["referrer_id"].astype(str), "ts": ref["ts"]}))
    a = pd.concat(parts, ignore_index=True)
    return a.groupby(["user_id", "node"], as_index=False)["ts"].min()


def _components(a: pd.DataFrame, cap: int):
    n_users = a.groupby("node")["user_id"].nunique()
    keep = n_users[(n_users >= 2) & ((n_users <= cap) | n_users.index.str.startswith("r:"))].index
    e = a[a["node"].isin(keep)]
    users = pd.Index(a["user_id"].unique())
    nodes = pd.Index(e["node"].unique())
    n = len(users) + len(nodes)
    iu = users.get_indexer(e["user_id"])
    inode = nodes.get_indexer(e["node"]) + len(users)
    adj = coo_matrix((np.ones(len(iu)), (iu, inode)), shape=(n, n))
    _, comp = connected_components(adj, directed=False)
    ucomp = pd.Series(comp[: len(users)], index=users)
    ntype = pd.Series(nodes.str[0], index=comp[len(users):] if len(nodes) else [])
    link_types = ntype.groupby(level=0).nunique() if len(nodes) else pd.Series(dtype=float)
    return ucomp, link_types


def graph_features(t: dict[str, pd.DataFrame], feats: pd.DataFrame, cap: int = 15) -> pd.DataFrame:
    """Point-in-time graph features for each user at their `score_ts`."""
    a = associations(t)
    signup = t["users"].set_index("user_id")["signup_ts"]
    out = []
    for d, grp in feats.groupby((feats["score_ts"] // DAY).astype(int)):
        cutoff = d * DAY
        snap = a[a["ts"] <= cutoff]
        if snap.empty:
            continue
        ucomp, link_types = _components(snap, cap)
        sizes = ucomp.value_counts()
        members = {}
        for uid in grp["user_id"]:
            if uid not in ucomp.index:
                out.append((uid, 1, 0, 0))
                continue
            c = ucomp[uid]
            size = int(sizes[c])
            if size == 1:
                out.append((uid, 1, 0, 0))
                continue
            if c not in members:
                members[c] = np.sort(signup.reindex(ucomp.index[ucomp.to_numpy() == c]).to_numpy())
            s = members[c]
            me = signup[uid]
            burst = int(np.searchsorted(s, me + 7 * DAY, "right") - np.searchsorted(s, me - 7 * DAY, "left")) - 1
            out.append((uid, size, burst, int(link_types.get(c, 0))))
    g = pd.DataFrame(out, columns=["user_id", *GRAPH_FEATURES])
    return feats.drop(columns=[c for c in GRAPH_FEATURES if c in feats.columns]).merge(g, on="user_id", how="left").fillna(
        {"comp_users": 1, "ring_score": 0, "link_types": 0}
    )


def louvain_purity(t: dict[str, pd.DataFrame], cap: int = 15, min_size: int = 5, seed: int = 0) -> pd.DataFrame:
    """INVESTIGATION (uses labels): Louvain communities on the full-period graph and how pure
    they are. Shows whether communities line up with real rings."""
    a = associations(t)
    n_users = a.groupby("node")["user_id"].nunique()
    keep = n_users[(n_users >= 2) & ((n_users <= cap) | n_users.index.str.startswith("r:"))].index
    e = a[a["node"].isin(keep)]
    G = nx.Graph()
    G.add_edges_from(zip("u:" + e["user_id"].astype(str), e["node"]))
    lab = t["users"].set_index("user_id")
    rows = []
    # Sort components, nodes and edges: set order depends on Python's per-process string
    # hashing, and Louvain's result depends on node order, so this keeps runs reproducible.
    for comp in sorted(nx.connected_components(G), key=min):
        users = [int(n[2:]) for n in comp if n.startswith("u:")]
        if len(users) < min_size:
            continue
        sub = nx.Graph()
        sub.add_nodes_from(sorted(comp))
        sub.add_edges_from(sorted(tuple(sorted(e)) for e in G.subgraph(comp).edges()))
        for k, com in enumerate(nx.community.louvain_communities(sub, seed=seed)):
            us = [int(n[2:]) for n in com if n.startswith("u:")]
            if len(us) < min_size:
                continue
            L = lab.loc[us]
            top_ring = L.loc[L["is_farmer"] == 1, "ring_id"].value_counts()
            rows.append(
                {
                    "users": len(us),
                    "farmer_share": float(L["is_farmer"].mean()),
                    "main_variant": L.loc[L["is_farmer"] == 1, "variant"].mode().iat[0] if L["is_farmer"].any() else "none",
                    "share_from_one_ring": float(top_ring.iloc[0] / len(us)) if len(top_ring) else 0.0,
                    "power_users": int((L["segment"] == "power").sum()),
                }
            )
    return pd.DataFrame(rows).sort_values("users", ascending=False).reset_index(drop=True)
