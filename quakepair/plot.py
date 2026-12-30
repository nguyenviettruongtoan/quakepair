"""Render an audit sheet from the same posterior as the exported CSVs."""

import numpy as np
from matplotlib.figure import Figure
from .model import GRID

INK = "#142f46"
TEAL = "#087d76"
ORANGE = "#c45b26"


def render(left, right, g, posterior, chosen, threshold, path):
    fig = Figure(figsize=(11, 6.4), facecolor="#f5f7f9")
    fig.text(0.065, 0.91, "QuakePair", fontsize=25, weight="bold", color=INK)
    fig.text(
        0.065,
        0.852,
        f"{len(left.ids):,} early events    /    {len(right.ids):,} later events    /    {len(chosen):,} pairs above {threshold:.0%}",
        fontsize=12,
        color=INK,
    )
    fig.text(
        0.935,
        0.923,
        "CATALOGUE ALIGNMENT",
        ha="right",
        fontsize=10,
        weight="bold",
        color=TEAL,
    )
    ax = fig.add_axes([0.08, 0.19, 0.36, 0.52])
    bx = fig.add_axes([0.55, 0.19, 0.39, 0.52])
    for axis in [ax, bx]:
        axis.spines[:].set_visible(False)
        axis.tick_params(colors=INK, length=0, pad=6)
        axis.grid(axis="y", color="#e0e5ea")
        axis.set_axisbelow(True)
    ax.set_title(
        "Clock at each end  ·  right − left",
        loc="left",
        pad=18,
        color=INK,
        weight="bold",
    )
    ax.bar(GRID - 0.21, posterior.clock, color=TEAL, width=0.4, label="Initial")
    ax.bar(GRID + 0.21, posterior.ending, color=ORANGE, width=0.4, label="Final")
    ax.set_ylim(0, max(posterior.clock.max(), posterior.ending.max()) * 1.24)
    ax.legend(frameon=False, ncol=2, loc="upper center")
    ax.set_xticks(np.arange(-12, 13, 4))
    ax.set_xlabel("Offset (seconds)", color=INK, labelpad=10)
    ax.set_ylabel("Probability", color=INK)
    bx.set_title(
        "Which links need review?", loc="left", pad=18, color=INK, weight="bold"
    )
    p = posterior.pairs
    if len(p):
        indices = np.argsort(abs(p - threshold), kind="stable")[:8]
        names = [f"{left.ids[g.source[e]]} / {right.ids[g.target[e]]}" for e in indices]
        if any(len(name) > 13 for name in names):
            names = [f"CSV row {e+2}" for e in indices]
        bx.barh(
            range(len(indices)),
            p[indices],
            color=[TEAL if e in chosen else ORANGE for e in indices],
            height=0.65,
        )
        bx.set_yticks(range(len(indices)), names, fontsize=9)
        bx.invert_yaxis()
        for i, e in enumerate(indices):
            bx.text(
                max(0.02, p[e] - 0.02) if p[e] > 0.2 else p[e] + 0.02,
                i,
                f"{p[e]:.1%}",
                ha="right" if p[e] > 0.2 else "left",
                va="center",
                fontsize=9,
                color="white" if p[e] > 0.2 else INK,
            )
    else:
        bx.text(0.5, 0.5, "No candidate links", ha="center")
        bx.set_yticks([])
    bx.set_xlim(0, 1)
    bx.axvline(threshold, color=INK, ls="--", lw=1)
    bx.set_xlabel("Pair probability  ·  nearest to threshold", color=INK, labelpad=10)
    fig.text(
        0.065,
        0.04,
        f"Redraw probability {posterior.breaks.sum():.1%}    /    {len(g.target):,} candidates    /    {posterior.peak:,} peak frontier states",
        color=INK,
    )
    fig.savefig(path, dpi=155)
