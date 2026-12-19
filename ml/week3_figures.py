"""Week 3 report chart: do 80% ranges for pooled care-days contain the truth 80% of the time?
Run after cost_model.py: uv run python ml/week3_figures.py
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from eda import BLUE, ORANGE, REF, TEXT2  # also applies the shared chart style
from features import FIGURES, REPORTS

AQUA = "#00b894"  # reference palette slot 3


def main():
    cov = pd.DataFrame(json.loads((REPORTS / "cost_model.json").read_text())["coverage_80pct_intervals"])
    series = [("random", "Random pets, independent maths", BLUE),
              ("same_rescuer", "One rescuer's pets, independent maths", ORANGE),
              ("same_rescuer_rho", "One rescuer's pets, with rescuer correlation", AQUA)]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.axhline(80, color=REF, linewidth=1.2, linestyle=(0, (4, 3)), zorder=0.5)
    ax.text(4.15, 80.8, "target 80%", color=TEXT2, fontsize=8.5, ha="left", va="bottom")
    for key, label, color in series:
        t = cov[(cov.design == key) & (cov.pool_size > 1)]
        ax.plot(t.pool_size, t.coverage_pct, color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
        last = t.iloc[-1]
        ax.annotate(f"{last.coverage_pct:.0f}%  (±{last.half_width_pct_of_mean:.0f}%)",
                    (last.pool_size, last.coverage_pct), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=TEXT2)
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 30], ["5", "10", "30"])
    ax.minorticks_off()
    ax.set_xlim(4, 60)
    ax.set_ylim(40, 90)
    ax.set_xlabel("Pets in the pool")
    ax.set_ylabel("% of pools whose 80% range\ncontains the observed care-days")
    ax.set_title("Pooled ranges need the rescuer correlation to be honest", loc="left")
    ax.legend(frameon=False, loc="lower left", fontsize=8.5)
    fig.savefig(FIGURES / "08_pooled_coverage.png")
    plt.close(fig)
    print("ok")


if __name__ == "__main__":
    main()
