"""Week 2 report charts: calibration before/after, and care-days predicted vs observed.
Run after calibrate_stay.py: uv run python ml/week2_figures.py
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from care_days import OBSERVED_CAPPED_90, care_days
from cv import ARTIFACTS
from eda import BLUE, ORANGE, REF, TEXT2  # also applies the shared chart style
from features import FIGURES, LONG_STAY, load_train


def load(name):
    oof = pd.read_csv(ARTIFACTS / f"oof_cal_{name}.csv")
    return oof[[f"p{k}" for k in range(5)]].to_numpy(), oof.y.to_numpy()


def binned(x, obs, n_bins=10):
    b = pd.qcut(x, n_bins, labels=False, duplicates="drop")
    return pd.DataFrame({"x": x, "o": obs, "b": b}).groupby("b").mean()


def main():
    raw_P, y = load("none")
    cal_P, _ = load("vector_seg")
    is_long = (y == LONG_STAY).astype(float)
    df = load_train()
    assert (pd.read_csv(ARTIFACTS / "oof_cal_none.csv").PetID.values == df.PetID.values).all()

    # 1. Reliability: raw vs calibrated, plus the no-photo segment for each.
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=True)
    for ax, (title, P) in zip(axes, [("Raw LightGBM", raw_P), ("Calibrated (vector + segments)", cal_P)]):
        t = binned(P[:, LONG_STAY], is_long)
        ax.plot([0, 0.8], [0, 0.8], color=REF, linewidth=1.2, linestyle=(0, (4, 3)), zorder=0.5)
        ax.plot(t.x, t.o, color=BLUE, linewidth=2, marker="o", markersize=6, markeredgecolor="white",
                markeredgewidth=1.5, label="all listings (deciles)")
        no_photo = (df.PhotoAmt == 0).to_numpy()
        px, ox = P[no_photo, LONG_STAY].mean(), is_long[no_photo].mean()
        ax.plot([px], [ox], marker="D", markersize=9, color=ORANGE, markeredgecolor="white",
                markeredgewidth=1.5, linestyle="none", label="no-photo listings (n=341)")
        ax.annotate(f"{(px - ox) * 100:+.1f} pp", (px, ox), xytext=(-10, 10), textcoords="offset points", ha="right",
                    fontsize=8.5, color=TEXT2)
        ax.set_xlim(0, 0.8)
        ax.set_ylim(0, 0.8)
        ax.grid(axis="x", visible=True)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Predicted P(not adopted after 100 days)")
    axes[0].set_ylabel("Observed share")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8.5)
    fig.suptitle("Calibration on held-out folds (nested CV)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES / "06_calibration_before_after.png")
    plt.close(fig)

    # 2. Care-days: predicted vs observed by decile of prediction.
    pred = care_days(cal_P, 90.0)
    obs = OBSERVED_CAPPED_90[y]
    t = binned(pred, obs)
    fig, ax = plt.subplots(figsize=(5.0, 4.4))
    ax.plot([20, 75], [20, 75], color=REF, linewidth=1.2, linestyle=(0, (4, 3)), zorder=0.5)
    ax.plot(t.x, t.o, color=BLUE, linewidth=2, marker="o", markersize=6, markeredgecolor="white",
            markeredgewidth=1.5)
    ax.set_xlim(20, 75)
    ax.set_ylim(20, 75)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Predicted care-days in first 90 days")
    ax.set_ylabel("Observed (class midpoints)")
    ax.set_title("Expected care-days, by tenth of prediction", loc="left")
    fig.savefig(FIGURES / "07_care_days_calibration.png")
    plt.close(fig)
    print("ok")


if __name__ == "__main__":
    main()
