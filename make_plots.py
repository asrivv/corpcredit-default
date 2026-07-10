"""
make_plots.py -- the three charts that go in the README.

1. ROC curves: full model vs static-ratios-only vs momentum-only
2. realized distress rate by model decile (does the score sort risk)
3. recovery rate distributions by seniority (the capital stack picture)

run: python make_plots.py   (after train_default.py + recovery_model.py)
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

# colors i settled on -- blue / teal / amber, plus a light->dark blue ramp
# for the seniority chart since the stack is ordered
C_FULL, C_MOM, C_STAT = "#2a78d6", "#1baf7a", "#eda100"
RAMP = {"secured": "#0d366b", "senior_unsecured": "#2a78d6", "subordinated": "#86b6ef"}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
SURFACE = "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": GRID, "grid.linewidth": 0.8,
    "font.family": "sans-serif", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
})


def strip_ax(ax):
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)


def roc_plot():
    with open("outputs/metrics.json") as f:
        m = json.load(f)
    scores = pd.read_csv("outputs/test_scores.csv")

    # re-scoring the crippled models just for the curves would mean retraining,
    # so those two live in metrics.json from train time -- here i only have the
    # full model's test scores, and i re-derive its curve + quote the others' AUCs
    fpr, tpr, _ = roc_curve(scores["distress_12m"], scores["score"])

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    strip_ax(ax)
    ax.plot(fpr, tpr, color=C_FULL, lw=2, zorder=3)
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.2, ls="--", zorder=1)

    ax.annotate(f"full model  AUC {m['auc_full']:.3f}", (0.42, 0.90),
                color=C_FULL, fontweight="bold", fontsize=10)
    ax.annotate(f"spread momentum only  AUC {m['auc_momentum_only']:.3f}", (0.42, 0.82),
                color="#12805a", fontsize=10)  # darker teal so it reads on the light bg
    ax.annotate(f"static ratios only  AUC {m['auc_static_only']:.3f}", (0.42, 0.74),
                color="#a06d00", fontsize=10)  # darker amber, same reason
    ax.annotate("(curve shown: full model)", (0.42, 0.66), color=MUTED, fontsize=8.5)

    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("12m distress prediction, out-of-time test (2021-2023)",
                 color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig("outputs/roc.png", dpi=160)
    print("wrote outputs/roc.png")


def decile_plot():
    with open("outputs/metrics.json") as f:
        m = json.load(f)
    rates = m["decile_distress_rates"]
    xs = [int(k) for k in sorted(rates, key=int)]
    ys = [rates[str(k)] * 100 for k in xs]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    strip_ax(ax)
    ax.bar(xs, ys, color=C_FULL, width=0.72, zorder=3)
    # label the two ends -- that's the story, no need to ink every bar
    ax.annotate(f"{ys[0]:.1f}%", (xs[0], ys[0]), ha="center", va="bottom",
                xytext=(0, 3), textcoords="offset points", color=INK2, fontsize=9)
    ax.annotate(f"{ys[-1]:.1f}%", (xs[-1], ys[-1]), ha="center", va="bottom",
                xytext=(0, 3), textcoords="offset points", color=INK, fontsize=10,
                fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xlabel("model score decile (0 = safest)")
    ax.set_ylabel("realized 12m distress rate (%)")
    ax.set_title("the score actually sorts risk", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig("outputs/deciles.png", dpi=160)
    print("wrote outputs/deciles.png")


def recovery_plot():
    rec = pd.read_csv("outputs/recovery_oof.csv")
    order = ["secured", "senior_unsecured", "subordinated"]
    labels = {"secured": "secured", "senior_unsecured": "senior unsecured",
              "subordinated": "subordinated"}
    rng = np.random.default_rng(3)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.grid(axis="x", zorder=0)
    ax.set_axisbelow(True)
    for yi, sen in enumerate(order):
        g = rec[rec.seniority == sen]
        jitter = rng.uniform(-0.16, 0.16, len(g))
        ax.scatter(g.recovery_rate * 100, yi + jitter, s=16, color=RAMP[sen],
                   alpha=0.55, edgecolors="none", zorder=3)
        mean = g.recovery_rate.mean() * 100
        ax.plot([mean, mean], [yi - 0.28, yi + 0.28], color=INK, lw=2, zorder=4)
        ax.annotate(f"mean {mean:.0f}", (mean, yi - 0.36), ha="center",
                    color=INK, fontsize=9, fontweight="bold")

    ax.set_yticks(range(len(order)), [labels[s] for s in order])
    ax.tick_params(axis="y", colors=INK2)
    ax.invert_yaxis()  # secured on top, like an actual capital stack
    ax.set_xlabel("realized recovery (cents on the dollar)")
    ax.set_title("same default, very different outcomes by seniority",
                 color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig("outputs/recovery_by_seniority.png", dpi=160)
    print("wrote outputs/recovery_by_seniority.png")


if __name__ == "__main__":
    roc_plot()
    decile_plot()
    recovery_plot()
