"""Figure 1 for the report: engagement by label (H1) and heart-rate synchrony by pair type (H2b).

Reads the outputs of analysis_protocol.ipynb (data/processed/trials.csv, pairs.csv), so run the notebook first.
Writes figures/report_fig1.pdf (for LaTeX) and figures/report_fig1.png (preview).
Run from data_processing/code/:  python report_figures.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parent.parent
trials = pd.read_csv(ROOT / "data" / "processed" / "trials.csv")
pairs = pd.read_csv(ROOT / "data" / "processed" / "pairs.csv")

# Validated categorical slots 1-3 (colorblind-safe as a set); x-axis labels name every group.
COL = {"AI": "#eb6834", "Human": "#2a78d6", "AA": "#eb6834", "HA": "#1baf7a", "HH": "#2a78d6"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
rng = np.random.default_rng(2026)

plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "pdf.fonttype": 42})


def raincloud(ax, values, x, color, side=-1, width=0.34, dot_size=9, dot_alpha=0.75, jitter=0.06):
    """Half violin on one side, thin box at the centre, jittered dots on the other side."""
    v = np.asarray(values, float)
    grid = np.linspace(v.min(), v.max(), 200)
    dens = gaussian_kde(v)(grid)
    dens = dens / dens.max() * width
    ax.fill_betweenx(grid, x, x + side * dens, color=color, alpha=0.30, lw=0)
    ax.plot(x + side * dens, grid, color=color, lw=0.8)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    ax.add_patch(plt.Rectangle((x - 0.035, q1), 0.07, q3 - q1, fc="white", ec=INK2, lw=0.8, zorder=3))
    ax.plot([x - 0.035, x + 0.035], [med, med], color=INK, lw=1.4, zorder=4)
    xs = x - side * (0.12 + rng.uniform(0, jitter, len(v)))
    ax.scatter(xs, v, s=dot_size, color=color, alpha=dot_alpha, lw=0, zorder=2)
    return xs


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


fig, (a, b) = plt.subplots(1, 2, figsize=(3.45, 2.45), gridspec_kw={"width_ratios": [2, 3]})

# A: per-participant mean engagement under each label, lines join the same person
pm = trials.pivot_table(index="participant", columns="condition", values="nes")
xa = raincloud(a, pm["AI"], 0, COL["AI"], side=-1)
xh = raincloud(a, pm["Human"], 1, COL["Human"], side=1)
order_ai, order_h = pm["AI"].to_numpy(), pm["Human"].to_numpy()
for x0, y0, x1, y1 in zip(xa, order_ai, xh, order_h):
    a.plot([x0, x1], [y0, y1], color=INK2, lw=0.4, alpha=0.35, zorder=1)
a.set_xticks([0, 1]); a.set_xticklabels(["AI", "Human"])
a.set_xlim(-0.55, 1.55)
a.set_ylabel("Engagement (NES, 1–7)")
a.set_xlabel("Declared author")
a.set_title("A  Engagement", loc="left", fontweight="bold")
style(a)

# B: heart-rate synchrony of every pair of listeners, by how many of the two saw the Human label
for x, t in enumerate(["AA", "HA", "HH"]):
    raincloud(b, pairs.loc[pairs["pair_type"] == t, "z"], x, COL[t], side=-1, width=0.38, dot_size=3, dot_alpha=0.45, jitter=0.10)
b.axhline(0, color=INK2, lw=0.7, ls=(0, (3, 2)))
b.set_xticks([0, 1, 2]); b.set_xticklabels(["Both\nAI", "One\neach", "Both\nHuman"])
b.set_xlim(-0.6, 2.45)
b.set_ylabel("Pair HR synchrony (Fisher z)")
b.set_xlabel("Labels heard by the pair")
b.set_title("B  Heart-rate synchrony", loc="left", fontweight="bold")
style(b)

fig.tight_layout(pad=0.3, w_pad=0.8)
for ext in ("pdf", "png"):
    fig.savefig(ROOT / "figures" / f"report_fig1.{ext}", dpi=300, bbox_inches="tight")
print("written figures/report_fig1.pdf and .png")
