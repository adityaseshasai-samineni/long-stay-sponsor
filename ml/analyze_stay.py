"""Week 1: calibration, error analysis and feature importance for the chosen stay model.

Reads the out-of-fold predictions written by train_stay.py.
Writes figures to reports/figures/ and numbers to reports/stay_analysis.json.
Run: uv run python ml/analyze_stay.py [model_name]   (default: lgbm_tab)
"""
from __future__ import annotations

import json
import sys

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from eda import BLUE, GRID, REF, TEXT, TEXT2  # also applies the shared chart style
from features import FIGURES, LONG_STAY, REPORTS, ROOT, derived_features, load_labels, load_train

ARTIFACTS = ROOT / "artifacts"


def reliability(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> tuple[pd.DataFrame, float]:
    bins = pd.qcut(p, n_bins, labels=False, duplicates="drop")
    t = pd.DataFrame({"p": p, "y": y, "b": bins}).groupby("b").agg(
        pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    ece = float((t.n * (t.pred - t.obs).abs()).sum() / t.n.sum())
    return t, ece


def segment_table(seg: pd.Series, p: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    rows = []
    for k, idx in seg.groupby(seg, observed=True).groups.items():
        yy, pp = y[idx], p[idx]
        rows.append({"segment": str(k), "n": len(idx),
                     "observed_pct": round(yy.mean() * 100, 1),
                     "predicted_pct": round(pp.mean() * 100, 1),
                     "auc": round(roc_auc_score(yy, pp), 3) if 0 < yy.mean() < 1 else None,
                     "brier": round(float(np.mean((pp - yy) ** 2)), 4)})
    return pd.DataFrame(rows)


def main(model_name: str = "lgbm_tab") -> None:
    df = load_train()
    d = derived_features(df)
    labels = load_labels()
    oof = pd.read_csv(ARTIFACTS / f"oof_{model_name}.csv")
    assert (oof.PetID.values == df.PetID.values).all()
    p = oof[f"p{LONG_STAY}"].to_numpy()
    y = (oof.y == LONG_STAY).astype(int).to_numpy()
    out: dict = {"model": model_name}

    # 1. Reliability of P(long stay).
    rel, ece = reliability(p, y)
    out["ece_long_stay"] = round(ece, 4)
    out["reliability"] = rel.round(4).reset_index(drop=True).to_dict("records")
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 0.8], [0, 0.8], color=REF, linewidth=1.2, linestyle=(0, (4, 3)), zorder=0.5)
    ax.plot(rel.pred, rel.obs, color=BLUE, linewidth=2, marker="o", markersize=6,
            markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xlim(0, 0.8)
    ax.set_ylim(0, 0.8)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Predicted P(not adopted after 100 days)")
    ax.set_ylabel("Observed share")
    ax.set_title(f"Calibration, out-of-fold (ECE {ece:.3f})", loc="left")
    ax.text(0.79, 0.74, "perfect", color=TEXT2, fontsize=8.5, ha="right", rotation=45)
    fig.savefig(FIGURES / "04_calibration_long_stay.png")
    plt.close(fig)

    # 2. Ranking usefulness: if we flag the top X% by risk, how many are real long-stayers?
    order = np.argsort(-p)
    base = y.mean()
    lift = []
    for frac in (0.05, 0.10, 0.20, 0.30):
        k = int(len(p) * frac)
        prec = y[order[:k]].mean()
        lift.append({"top_pct": int(frac * 100), "precision_pct": round(prec * 100, 1),
                     "lift": round(prec / base, 2),
                     "recall_pct": round(y[order[:k]].sum() / y.sum() * 100, 1)})
    out["base_rate_pct"] = round(base * 100, 1)
    out["top_k"] = lift

    # 3. Error analysis by segment.
    segs = {
        "species": df.Type.map({1: "dog", 2: "cat"}),
        "age": pd.cut(df.Age, [-1, 2, 5, 12, 36, 300],
                      labels=["0-2 mo", "3-5 mo", "6-12 mo", "1-3 y", "3 y+"]),
        "photos": pd.cut(df.PhotoAmt, [-1, 0, 2, 5, 100], labels=["0", "1-2", "3-5", "6+"]),
        "state": df.State.map(labels["state"]).where(
            df.State.map(df.State.value_counts()) >= 400, "other"),
        "pets_in_listing": pd.cut(df.Quantity, [0, 1, 3, 30], labels=["1", "2-3", "4+"]),
        "description": pd.cut(d.desc_words, [-1, 20, 60, 5000], labels=["<=20 w", "21-60", "60+"]),
    }
    out["segments"] = {k: segment_table(v, p, y).to_dict("records") for k, v in segs.items()}

    # 4. Confident misses.
    cls = oof.y.to_numpy()
    fp = df.assign(p_long=p)[(p > 0.55) & (cls <= 1)]
    fn = df.assign(p_long=p)[(p < 0.12) & (cls == LONG_STAY)]
    cols = ["PetID", "Type", "Age", "Breed1", "Quantity", "Fee", "PhotoAmt", "State", "p_long", "AdoptionSpeed"]
    out["confident_misses"] = {
        "predicted_long_but_adopted_within_7d": {"n": len(fp), "examples": fp[cols].head(8).round(3).to_dict("records")},
        "predicted_quick_but_waited_100d+": {"n": len(fn), "examples": fn[cols].head(8).round(3).to_dict("records")},
    }

    # 5. Feature importance (gain) of the final model.
    booster = lgb.Booster(model_file=str(ARTIFACTS / "stay_lgbm_final.txt"))
    imp = pd.Series(booster.feature_importance("gain"), index=booster.feature_name())
    imp = (imp / imp.sum() * 100).sort_values()
    out["importance_gain_pct"] = imp.sort_values(ascending=False).round(1).to_dict()
    top = imp.tail(15)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    yy = np.arange(len(top))
    ax.barh(yy, top.values, height=0.6, color=BLUE, edgecolor="white", linewidth=2)
    for yi, v in zip(yy, top.values):
        ax.text(v + 0.3, yi, f"{v:.1f}%", va="center", fontsize=8.5, color=TEXT2)
    ax.set_yticks(yy, top.index)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Share of total split gain (%)")
    ax.set_title("What the final stay model relies on (top 15)", loc="left")
    fig.savefig(FIGURES / "05_feature_importance.png")
    plt.close(fig)

    (REPORTS / "stay_analysis.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"ECE={ece:.4f}  base long-stay rate={base:.3f}")
    print("top-k:", lift)
    for k, v in out["segments"].items():
        print(k, [(r["segment"], r["n"], r["observed_pct"], r["predicted_pct"], r["auc"]) for r in v])
    print("confident misses:", {k: v["n"] for k, v in out["confident_misses"].items()})
    print("importance:", list(out["importance_gain_pct"].items())[:10])


if __name__ == "__main__":
    main(*sys.argv[1:])
