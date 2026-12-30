"""Inspect the time-resolved holdout, preserving all hours and paired decisions."""

import csv
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np

from quakepair.plot import TEAL, INK, ORANGE


def report(folder):
    with (folder / "test.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["method"] == "adaptive"]
    with (folder / "summary.csv").open() as stream:
        summary = list(csv.DictReader(stream))
    fig = Figure(figsize=(11, 6), facecolor="#f5f7f9")
    fig.text(
        0.075,
        0.91,
        "When does the clock change?",
        fontsize=21,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.075,
        0.85,
        "Posterior probability of a redraw in each one-hour catalogue pair",
        fontsize=12,
        color=INK,
    )
    print("QUAKEPAIR   /   SCEDC   /   held-out comparisons")
    print("\nMicro F1       original     shift    sparse     reset")
    for name in dict.fromkeys(r["method"] for r in summary):
        scores = [float(r["f1"]) for r in summary if r["method"] == name]
        print(f"{name:14} " + "".join(f"{v:10.4f}" for v in scores))
    print("\nScenario       P(redraw) > 0.5      median time")
    for i, (group, label, color) in enumerate(
        [
            ("shift", "Stable shift", TEAL),
            ("sparse", "Sparse", INK),
            ("reset", "Sign flip", ORANGE),
        ]
    ):
        ax = fig.add_axes([0.17, 0.615 - i * 0.21, 0.77, 0.16])
        subset = [r for r in rows if r["scenario"] == group]
        p = np.array([float(r["redraw"]) for r in subset])
        times = [float(r["ms"]) for r in subset]
        print(
            f"{group:14} {(p>.5).sum():3} / {len(p):2}                {np.median(times):6.3f} ms"
        )
        ax.bar(np.arange(len(p)), p, color=color, width=0.83)
        ax.set_xlim(-0.7, len(p) - 0.3)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.5, 1])
        ax.axhline(0.5, color=INK, alpha=0.5, ls="--", lw=0.9)
        ax.axvline(23.5, color=INK, lw=1)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=INK, length=0)
        ax.text(-0.18, 0.48, label, transform=ax.transAxes, weight="bold", color=INK)
        if i == 2:
            ax.set_xticks(range(0, 48, 4), [f"{x%24:02}" for x in range(0, 48, 4)])
        else:
            ax.set_xticks([])
    fig.text(0.36, 0.095, "07 July 2019  ·  UTC", color=INK, ha="center")
    fig.text(0.75, 0.095, "05 April 2020  ·  UTC", color=INK, ha="center")
    fig.savefig(folder / "hours.png", dpi=155)


if __name__ == "__main__":
    report(Path("out"))
