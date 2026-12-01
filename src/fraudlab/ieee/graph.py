"""Entity graph on real data: link cards that share a device fingerprint or the same
physical-card fields, then use confirmed (matured) fraud in a card's component as a signal.

Nodes: entity (card_key), device fingerprint, card_base (card1..6 + addr1, i.e. the same card
seen with different account start dates). Attribute values shared by more than `cap`
entities (generic devices like a common iPhone build) are ignored: they link strangers.

Time safety: features for rows in week w come from a snapshot built ONLY from rows before
week w, with fraud labels counted only if they matured (`delay_days`) before the snapshot.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

DAY = 86400
GRAPH_COLUMNS = ["comp_entities", "comp_known_fraud", "comp_fraud_rate", "comp_linked"]


def _with_base(df: pd.DataFrame) -> pd.DataFrame:
    d = df[["TransactionID", "TransactionDT", "isFraud", "card_key", "device_fp"]].copy()
    cols = ["card1", "card2", "card3", "card4", "card5", "card6", "addr1"]
    d["card_base"] = df[cols].astype("string").fillna("").agg("_".join, axis=1)
    return d


def _edges(hist: pd.DataFrame, cap: int) -> pd.DataFrame:
    parts = []
    for col, pre in (("device_fp", "d:"), ("card_base", "c:")):
        e = hist[["card_key", col]].dropna().drop_duplicates()
        n = e.groupby(col)["card_key"].transform("size")
        e = e[(n >= 2) & (n <= cap)]
        parts.append(pd.DataFrame({"a": "e:" + e["card_key"], "b": pre + e[col].astype(str)}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["a", "b"])


def snapshot(hist: pd.DataFrame, label_cutoff: float, cap: int = 5):
    """Components over rows in `hist`; known fraud = labels with TransactionDT <= label_cutoff.
    Returns (node -> component id, component stats DataFrame)."""
    edges = _edges(hist, cap)
    ents = "e:" + pd.Series(hist["card_key"].unique())
    nodes = pd.Index(pd.concat([ents, edges["a"], edges["b"]]).unique())
    n = len(nodes)
    if len(edges):
        ia, ib = nodes.get_indexer(edges["a"]), nodes.get_indexer(edges["b"])
        adj = coo_matrix((np.ones(len(ia)), (ia, ib)), shape=(n, n))
        _, comp = connected_components(adj, directed=False)
    else:
        comp = np.arange(n)
    node_comp = pd.Series(comp, index=nodes)
    is_ent = nodes.str.startswith("e:")
    comp_entities = pd.Series(comp[is_ent]).value_counts()
    matured = hist[(hist["TransactionDT"] <= label_cutoff) & (hist["isFraud"] == 1)]
    fraud_ents = ("e:" + matured["card_key"]).unique()
    fc = node_comp.reindex(fraud_ents).dropna().astype(int)
    comp_fraud = fc.value_counts()
    stats = pd.DataFrame({"comp_entities": comp_entities}).join(
        comp_fraud.rename("comp_known_fraud"), how="left"
    ).fillna({"comp_known_fraud": 0})
    return node_comp, stats


def graph_features(
    df: pd.DataFrame, step_days: float = 7, delay_days: float = 30, cap: int = 5
) -> pd.DataFrame:
    """Point-in-time graph features for every row (NaN during the first week: no history)."""
    d = _with_base(df)
    t0, t1 = d["TransactionDT"].min(), d["TransactionDT"].max()
    step = step_days * DAY
    out = []
    T = t0 + step
    while T <= t1 + step:
        rows = d[(d["TransactionDT"] >= T) & (d["TransactionDT"] < T + step)]
        if len(rows):
            hist = d[d["TransactionDT"] < T]
            node_comp, stats = snapshot(hist, T - delay_days * DAY, cap)
            cands = pd.DataFrame(
                {
                    "e": ("e:" + rows["card_key"]).map(node_comp),
                    "d": ("d:" + rows["device_fp"].astype(str)).map(node_comp),
                    "c": ("c:" + rows["card_base"]).map(node_comp),
                },
                index=rows.index,
            )
            ent = pd.DataFrame(index=rows.index)
            known = np.zeros(len(rows))
            size = np.zeros(len(rows))
            for col in ("e", "d", "c"):
                cid = cands[col]
                k = cid.map(stats["comp_known_fraud"]).fillna(0).to_numpy()
                s = cid.map(stats["comp_entities"]).fillna(0).to_numpy()
                known = np.maximum(known, k)
                size = np.maximum(size, s)
            ent["TransactionID"] = rows["TransactionID"]
            ent["comp_entities"] = size
            ent["comp_known_fraud"] = known
            ent["comp_fraud_rate"] = known / np.maximum(size, 1)
            ent["comp_linked"] = (size >= 2).astype(int)
            out.append(ent)
        T += step
    g = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["TransactionID", *GRAPH_COLUMNS])
    return g


def add_graph(df: pd.DataFrame, **kw) -> pd.DataFrame:
    g = graph_features(df, **kw)
    return df.drop(columns=[c for c in GRAPH_COLUMNS if c in df.columns]).merge(
        g, on="TransactionID", how="left", validate="one_to_one"
    )


# ------------------------------------------------------------------ investigation helpers
def build_nx(hist: pd.DataFrame, cap: int = 5) -> nx.Graph:
    d = hist if "card_base" in hist.columns else _with_base(hist)
    G = nx.Graph()
    for a, b in _edges(d, cap).itertuples(index=False):
        G.add_edge(a, b)
    return G


def rank_rings(df: pd.DataFrame, cap: int = 5, min_entities: int = 4) -> pd.DataFrame:
    """Components ranked by number of fraud entities (uses labels: this is for INVESTIGATION
    of the past, not a feature)."""
    d = _with_base(df)
    G = build_nx(d, cap)
    ent_fraud = d.groupby("card_key")["isFraud"].agg(["sum", "size"])
    rows = []
    for i, comp in enumerate(sorted(nx.connected_components(G), key=min)):
        ents = [n[2:] for n in comp if n.startswith("e:")]
        if len(ents) < min_entities:
            continue
        ef = ent_fraud.loc[ents]
        rows.append(
            {
                "ring": i,
                "entities": len(ents),
                "devices": sum(1 for n in comp if n.startswith("d:")),
                "card_bases": sum(1 for n in comp if n.startswith("c:")),
                "txns": int(ef["size"].sum()),
                "fraud_txns": int(ef["sum"].sum()),
                "fraud_entities": int((ef["sum"] > 0).sum()),
                "entity_fraud_share": float((ef["sum"] > 0).mean()),
                "members": ents,
            }
        )
    r = pd.DataFrame(rows)
    if r.empty:
        return r
    return r.sort_values(["fraud_entities", "entity_fraud_share", "ring"], ascending=[False, False, True]).reset_index(drop=True)


def canonical(G: nx.Graph) -> nx.Graph:
    """Same graph with sorted nodes and edges. Set iteration order depends on Python's
    per-process string hashing, and Louvain's output depends on node order."""
    H = nx.Graph()
    H.add_nodes_from(sorted(G.nodes()))
    H.add_edges_from(sorted(tuple(sorted(e)) for e in G.edges()))
    return H


def louvain(G: nx.Graph, seed: int = 0) -> list[set]:
    return sorted(nx.community.louvain_communities(canonical(G), seed=seed), key=min)
