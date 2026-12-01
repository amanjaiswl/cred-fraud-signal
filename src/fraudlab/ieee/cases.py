"""Ring case studies on real data: pick suspicious components, pull SQL evidence, draw figures."""

from __future__ import annotations

from pathlib import Path

import duckdb
import networkx as nx
import numpy as np
import pandas as pd

from . import graph

DAY = 86400

EVIDENCE_SQL = """
SELECT
    card_key                                   AS entity,
    count(*)                                   AS txns,
    sum(isFraud)                               AS fraud_txns,
    round(min(TransactionDT) / 86400, 1)       AS first_day,
    round(max(TransactionDT) / 86400, 1)       AS last_day,
    round(sum(TransactionAmt), 2)              AS amount,
    count(DISTINCT device_fp)                  AS devices,
    string_agg(DISTINCT ProductCD, ',' ORDER BY ProductCD) AS products,
    string_agg(DISTINCT P_emaildomain, ',' ORDER BY P_emaildomain) AS emails,
    any_value(card4) || ' ' || any_value(card6) AS card_type,
    any_value(addr1)                           AS addr1
FROM ring_txn
GROUP BY card_key
ORDER BY first_day, entity
"""

SHARED_SQL = """
SELECT device_fp, count(DISTINCT card_key) AS cards, sum(isFraud) AS fraud_txns,
       round(min(TransactionDT) / 86400, 1) AS first_day, round(max(TransactionDT) / 86400, 1) AS last_day
FROM ring_txn
WHERE device_fp IS NOT NULL
GROUP BY device_fp
HAVING count(DISTINCT card_key) >= 2
ORDER BY cards DESC, device_fp
LIMIT 10
"""


def pick_cases(rings: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """Pick k varied rings: the largest pure-fraud ring, the biggest mixed ring, and the ring
    with the most fraud entities among the rest."""
    if rings.empty:
        return rings
    chosen = []
    pure = rings[rings["entity_fraud_share"] >= 0.8].sort_values("entities", ascending=False, kind="stable")
    if len(pure):
        chosen.append(pure.index[0])
    mixed = rings[(rings["entity_fraud_share"] < 0.8) & (rings["entity_fraud_share"] >= 0.2)]
    mixed = mixed.sort_values("fraud_entities", ascending=False, kind="stable")
    if len(mixed):
        chosen.append(mixed.index[0])
    for i in rings.index:
        if len(chosen) >= k:
            break
        if i not in chosen:
            chosen.append(i)
    return rings.loc[chosen].reset_index(drop=True)


def evidence(df: pd.DataFrame, members: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub = df[df["card_key"].isin(members)]
    con = duckdb.connect()
    try:
        con.register("ring_txn", sub)
        ent = con.execute(EVIDENCE_SQL).df()
        shared = con.execute(SHARED_SQL).df()
    finally:
        con.close()
    return ent, shared


def figures(df: pd.DataFrame, members: list[str], out: Path, title: str, cap: int = 5) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = df[df["card_key"].isin(members)].copy()
    order = sub.groupby("card_key")["TransactionDT"].min().sort_values().index
    ypos = {k: i for i, k in enumerate(order)}
    sub["y"] = sub["card_key"].map(ypos)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    for lab, color, name in ((0, "#9aa5b1", "legit"), (1, "#c0392b", "fraud")):
        s = sub[sub["isFraud"] == lab]
        ax.scatter(s["TransactionDT"] / DAY, s["y"], s=np.clip(s["TransactionAmt"] / 4, 6, 120),
                   c=color, alpha=0.75, label=name, edgecolors="none")
    ax.set_xlabel("day")
    ax.set_ylabel("card entity (ordered by first seen)")
    ax.set_yticks([])
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("timeline (dot size = amount)")

    ax = axes[1]
    G = graph.build_nx(sub, cap=cap)
    G = G.subgraph(nx.node_connected_component(G, "e:" + members[0])).copy() if ("e:" + members[0]) in G else G
    ent_f = sub.groupby("card_key")["isFraud"].max()
    colors, sizes = [], []
    for n in G.nodes:
        if n.startswith("e:"):
            colors.append("#c0392b" if ent_f.get(n[2:], 0) else "#3b6ea5")
            sizes.append(60)
        elif n.startswith("d:"):
            colors.append("#f0b429")
            sizes.append(30)
        else:
            colors.append("#7b8794")
            sizes.append(30)
    pos = nx.spring_layout(G, seed=0)
    nx.draw_networkx(G, pos, ax=ax, node_color=colors, node_size=sizes, with_labels=False,
                     edge_color="#c8ccd0", width=0.8)
    ax.set_title("links: red=fraud card, blue=good card,\nyellow=device, grey=same card fields", fontsize=9)
    ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def run_cases(df: pd.DataFrame, out_dir: Path, k: int = 3, cap: int = 5) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rings = graph.rank_rings(df, cap=cap)
    rings.drop(columns=["members"]).head(25).to_csv(out_dir / "top_rings.csv", index=False)
    cases = pick_cases(rings, k)
    res = []
    for i, row in cases.iterrows():
        members = list(row["members"])
        parent = len(members)
        if parent > 60:
            members = densest_community(df, members, cap)
        ent, shared = evidence(df, members)
        ent.to_csv(out_dir / f"case_{i + 1}_entities.csv", index=False)
        shared.to_csv(out_dir / f"case_{i + 1}_shared_devices.csv", index=False)
        title = f"Case {i + 1}: {len(members)} linked cards"
        if parent > len(members):
            title += f" (densest Louvain community inside a {parent:,}-card cluster)"
        figures(df, members, out_dir / f"case_{i + 1}.png", title)
        sub = df[df["card_key"].isin(members)]
        res.append(
            {k2: (v if k2 != "members" else len(v)) for k2, v in row.items()}
            | {
                "case": i + 1,
                "cluster_entities": parent,
                "case_entities": len(members),
                "case_fraud_entities": int(sub.groupby("card_key")["isFraud"].max().sum()),
                "case_txns": int(len(sub)),
                "case_fraud_txns": int(sub["isFraud"].sum()),
                "case_amount": float(sub["TransactionAmt"].sum()),
            }
        )
    return res


def densest_community(df: pd.DataFrame, members: list[str], cap: int = 5, min_size: int = 5) -> list[str]:
    """Inside a big cluster, return the Louvain community with the most fraud cards
    (ties broken by fraud share). Investigation step: labels are allowed here."""
    sub = df[df["card_key"].isin(members)]
    G = graph.build_nx(sub, cap=cap)
    fraud = sub.groupby("card_key")["isFraud"].max()
    best, best_key = members, (-1, -1.0)
    for com in graph.louvain(G):
        ents = [n[2:] for n in com if n.startswith("e:")]
        if len(ents) < min_size:
            continue
        f = fraud.reindex(ents).fillna(0)
        key = (int(f.sum()), float(f.mean()))
        if key > best_key:
            best, best_key = ents, key
    return best
