"""Figures for the real-data results, built only from the CSVs the pipeline wrote."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

BLUE, RED, GREY, GOLD, TEAL = "#3b6ea5", "#b5483a", "#9aa5b1", "#d69e2e", "#2f855a"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    return plt


def hypothesis_lift(out: Path, img: Path) -> None:
    plt = _plt()
    h = pd.read_csv(out / "hypotheses.csv").sort_values("lift")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh(h["signal"], h["lift"], color=[RED if v < 1 else BLUE for v in h["lift"]])
    ax.axvline(1, color="gray", ls="--", lw=1)
    ax.set_xlabel("lift vs. average fraud rate (train period)")
    fig.tight_layout()
    fig.savefig(img / "hypothesis_lift.png", dpi=150)
    plt.close(fig)


def label_delay(out: Path, img: Path) -> None:
    plt = _plt()
    d = pd.read_csv(out / "label_delay.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    labels = [f"{e}: {s}" for e, s in zip(d["entity"], d["setting"])]
    ax.barh(labels, d["recall"], color=[RED if "leaky" in s else BLUE for s in d["setting"]])
    for i, (r, p) in enumerate(zip(d["recall"], d["precision"])):
        ax.text(r + 0.005, i, f"recall {r:.0%}, precision {p:.0%}", va="center", fontsize=8)
    ax.set_xlabel("share of test-period fraud caught by 'already has confirmed fraud'")
    ax.set_xlim(0, max(d["recall"]) * 1.6)
    fig.tight_layout()
    fig.savefig(img / "label_delay.png", dpi=150)
    plt.close(fig)


def comparison(out: Path, img: Path) -> None:
    plt = _plt()
    c = pd.read_csv(out / "comparison.csv")
    p = c.pivot(index="approach", columns="subset", values="precision@1.0%")
    p = p.sort_values("all fraud")
    fig, ax = plt.subplots(figsize=(8, 4))
    y = range(len(p))
    ax.barh([i + 0.2 for i in y], p["all fraud"], height=0.4, color=BLUE, label="all fraud")
    ax.barh([i - 0.2 for i in y], p["new fraud only"], height=0.4, color=GOLD, label="new fraud only")
    ax.set_yticks(list(y), p.index)
    ax.set_xlabel("precision when analysts review the riskiest 1% of transactions (test period)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(img / "precision_at_1pct.png", dpi=150)
    plt.close(fig)


def rule_backtest(out: Path, img: Path) -> None:
    plt = _plt()
    b = pd.read_csv(out / "rule_backtest_monthly.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for rule, g in b.groupby("rule"):
        ax.plot(g["month"], g["lift"], marker="o", ms=3, lw=1.4, label=rule)
    ax.axhline(1, color="gray", ls="--", lw=1)
    ax.set_xlabel("month (30-day buckets)")
    ax.set_ylabel("lift over that month's fraud rate")
    ax.set_yscale("log")
    ax.legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(img / "rule_backtest.png", dpi=150)
    plt.close(fig)


def adversarial(out: Path, img: Path) -> None:
    plt = _plt()
    a = pd.read_csv(out / "adversarial.csv")
    order = ["none", "cheap", "medium", "expensive"]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for (det, g), color in zip(a.groupby("detector", sort=False), [GREY, BLUE, TEAL, GOLD, RED]):
        g = g.set_index("attacker").loc[order]
        ax.plot(order, g["recall"], marker="o", label=det, color=color)
    ax.set_ylabel("recall at a fixed 1% review threshold")
    ax.set_xlabel("what the attacker changes")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(img / "adversarial.png", dpi=150)
    plt.close(fig)


def shap_global(out: Path, img: Path) -> None:
    plt = _plt()
    s = pd.read_csv(out / "shap_global.csv").head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(s.iloc[:, 0], s["mean_abs_shap"], color=BLUE)
    ax.set_xlabel("mean |SHAP| (log-odds), full model")
    fig.tight_layout()
    fig.savefig(img / "shap_global.png", dpi=150)
    plt.close(fig)


def make_all(out: str | Path) -> None:
    out = Path(out)
    img = out / "img"
    img.mkdir(parents=True, exist_ok=True)
    for f in (hypothesis_lift, label_delay, comparison, rule_backtest, adversarial, shap_global):
        f(out, img)
