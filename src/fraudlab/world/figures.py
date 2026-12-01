"""Figures for the rewards world, built only from the CSVs the pipeline wrote."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..ieee.figures import BLUE, GOLD, GREY, RED, TEAL, _plt

VARIANTS = ["device_farm", "cycling", "referral_ring", "redemption_dump"]


def rules_by_variant(out: Path, img: Path) -> None:
    plt = _plt()
    d = pd.read_csv(out / "rules_by_variant.csv")
    combos = [("naive", "v1", BLUE), ("adapted", "v1", RED), ("adapted", "v2", TEAL)]
    x = np.arange(len(VARIANTS))
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for i, (a, r, c) in enumerate(combos):
        row = d[(d["attacker"] == a) & (d["rules"] == r)].iloc[0]
        ax.bar(x + (i - 1) * 0.27, [row[v] for v in VARIANTS], 0.27, color=c,
               label=f"{a} farmers, rules {r}")
    ax.set_xticks(x, [v.replace("_", " ") for v in VARIANTS])
    ax.set_ylabel("share of farmer accounts flagged")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(img / "rules_by_variant.png", dpi=150)
    plt.close(fig)


def model_comparison(out: Path, img: Path) -> None:
    plt = _plt()
    d = pd.read_csv(out / "comparison.csv")
    order = ["rules v2, weighted", "isolation forest (no labels)", "model: per-account features",
             "model: + link & graph features", "model: retrained on adapted labels"]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    y = np.arange(len(order))
    for j, (world, c) in enumerate((("naive", BLUE), ("adapted", RED))):
        vals = [d.loc[(d["approach"] == a) & (d["attacker"] == world), "recall@3.0%"].squeeze() if
                ((d["approach"] == a) & (d["attacker"] == world)).any() else np.nan for a in order]
        ax.barh(y + (0.2 if j == 0 else -0.2), vals, 0.4, color=c, label=f"{world} farmers")
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.set_xlabel("farmers caught when reviewing the top 3% of users")
    ax.set_xlim(0, 1.05)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.4, -0.18), ncol=2)
    fig.tight_layout()
    fig.savefig(img / "model_comparison.png", dpi=150)
    plt.close(fig)


def false_positives(out: Path, img: Path) -> None:
    plt = _plt()
    d = pd.read_csv(out / "rules_test.csv")
    d = d[d["attacker"] == "adapted"].sort_values("power_users_flagged")
    fig, ax = plt.subplots(figsize=(7, 3.9))
    ax.barh(d["rule"], d["power_users_flagged"], color=GOLD, label="legit power users flagged")
    ax.barh(d["rule"], -d["recall"], color=GREY, label="farmers flagged (left)")
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("<- share of farmers flagged    |    share of power users flagged ->")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    fig.savefig(img / "rule_tradeoffs.png", dpi=150)
    plt.close(fig)


def make_all(out: str | Path) -> None:
    out = Path(out)
    img = out / "img"
    img.mkdir(parents=True, exist_ok=True)
    rules_by_variant(out, img)
    model_comparison(out, img)
    false_positives(out, img)
