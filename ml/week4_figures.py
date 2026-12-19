"""Week 4 report charts.
  09_photo_appeal.png  RMSE of each photo model vs predicting the mean
  10_feed_sim.png      simulated-donor study (synthetic): what each feed ranking does
Run after photo_appeal.py / build_photo.py and feed_sim.py.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eda import BLUE, GRID, REF, TEXT, TEXT2  # also applies the shared chart style
from features import FIGURES, REPORTS

LABELS = {
    "mean": "Predict the mean",
    "photo stats (6)": "Brightness, sharpness etc. (6 numbers)",
    "hand labels (12, not available in app)": "Kaggle's 12 hand labels (not in app)",
    "mnv2": "MobileNetV2", "mnv2 +mirror": "MobileNetV2 + mirror",
    "mnv2_int8": "MobileNetV2 int8", "mnv2_int8 +mirror": "MobileNetV2 int8 + mirror",
    "effl4": "EfficientNet-Lite4", "effl4 +mirror": "EfficientNet-Lite4 + mirror",
    "effl4_int8": "EfficientNet-Lite4 int8", "effl4_int8 +mirror": "EfficientNet-Lite4 int8 + mirror",
    "mnv2+effl4 +mirror": "Both networks + mirror",
}


def photo_chart():
    res = json.loads((REPORTS / "photo_appeal.json").read_text())
    rows = [r for r in res["results"]]
    chosen = res.get("chosen", {}).get("model")
    base = next(r["rmse"] for r in rows if r["model"] == "mean")
    rows = sorted(rows, key=lambda r: -r["rmse"])
    fig, ax = plt.subplots(figsize=(7.6, 0.36 * len(rows) + 1.3))
    y = range(len(rows))
    colors = [BLUE if r["model"] == chosen else "#9cc3ef" for r in rows]
    ax.barh(list(y), [r["rmse"] for r in rows], color=colors, height=0.62, zorder=2)
    for i, r in enumerate(rows):
        mb = f", {r['onnx_mb']:.0f} MB" if "onnx_mb" in r else ""
        ax.text(r["rmse"] + 0.03, i, f"{r['rmse']:.2f}{mb}", va="center", fontsize=8.5, color=TEXT2,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=3)
    ax.axvline(base, color=REF, linewidth=1.2, linestyle=(0, (4, 3)), zorder=0.5)
    ax.set_yticks(list(y), [LABELS.get(r["model"], r["model"]) + ("  (shipped)" if r["model"] == chosen else "")
                            for r in rows])
    lo = min(r["rmse"] for r in rows)
    ax.set_xlim(lo - 0.8, base + 0.6)
    ax.set_xlabel("RMSE on held-out photos, Pawpularity points (lower is better)")
    ax.set_title("Photo appeal: small networks recover a little of a noisy signal", loc="left")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIGURES / "09_photo_appeal.png")
    plt.close(fig)


RANKER_LABELS = {
    "newest": "Newest first", "random": "Random", "appeal": "Most appealing photo",
    "need (full model)": "Need, full model (gameable)", "need": "Need (standard presentation)",
    "need+appeal@0.25": "Need + a little appeal",
    "need+appeal@0.5": "Need + more appeal", "need, rotating": "Need, rotating (recommended)",
}


def feed_chart():
    res = json.loads((REPORTS / "feed_sim.json").read_text())["results"]["base"]
    rankers = list(RANKER_LABELS)
    panels = [("raised", "Money raised (RM thousands)", 1e-3),
              ("long_share_of_money", "Share of money reaching\npets that waited 100+ days (%)", 100),
              ("long_low_funded", "Low-appeal long-stayers\nwho got any sponsor (%)", 100)]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=True)
    for ax, (key, title, k) in zip(axes, panels):
        for i, r in enumerate(rankers):
            m, s = res[r][key]["mean"] * k, res[r][key]["sd"] * k
            ax.errorbar(m, i, xerr=s, fmt="o", color=BLUE, markersize=7, markeredgecolor="white",
                        markeredgewidth=1.5, ecolor=GRID, elinewidth=3, zorder=3)
            ax.text(m, i - 0.32, f"{m:.0f}", ha="center", va="bottom", fontsize=8, color=TEXT2)
        ax.set_title(title, loc="left", fontsize=9.5, color=TEXT)
        ax.set_ylim(len(rankers) - 0.5, -0.8)
        ax.grid(axis="y", visible=False)
        lo = min(res[r][key]["mean"] * k for r in rankers)
        hi = max(res[r][key]["mean"] * k for r in rankers)
        pad = (hi - lo) * 0.15 + 1e-9
        ax.set_xlim(lo - pad, hi + pad)
    axes[0].set_yticks(range(len(rankers)), [RANKER_LABELS[r] for r in rankers])
    fig.suptitle("Simulated donors (synthetic): need-first feeds send money to pets that wait longest",
                 x=0.01, y=1.06, ha="left", fontsize=11.5, color=TEXT)
    fig.text(0.01, -0.02, "Mean of 3 simulation seeds; bars show ±1 SD. Donor behaviour is assumed "
             "(assumptions in ml/feed_sim.py); pets, stays and goals are real.", fontsize=8, color=TEXT2)
    fig.savefig(FIGURES / "10_feed_sim.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    photo_chart()
    feed_chart()
    print("ok")
