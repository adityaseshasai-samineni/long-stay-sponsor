"""Week 2: tune LightGBM (tabular listing features) and test seed averaging.

Selection uses folds from one random split (seed 7). The chosen settings are then
re-scored on the reporting split (seed 42, the one used everywhere else), so the
reported gain isn't inflated by picking the best of many on the same folds.

Writes reports/stay_tuning.json. Run: uv run python ml/tune_stay.py
"""
from __future__ import annotations

import itertools
import json
import time

import numpy as np
import pandas as pd

from cv import N_CLASSES, fit_lgbm, make_folds, score
from features import LGBM_CATEGORICAL, REPORTS, TARGET, load_train, tabular_frame

GRID = {
    "learning_rate": [0.02, 0.05],
    "num_leaves": [7, 15, 31],
    "min_child_samples": [20, 50, 100],
    "colsample_bytree": [0.5, 0.8],
    "cat_smooth": [10, 50],
}


def cv_run(X, y, groups, folds, params, seeds=(0,)):
    oof = np.zeros((len(y), N_CLASSES))
    fold_scores, trees = [], []
    for tr, va in folds:
        p = np.zeros((len(va), N_CLASSES))
        for s in seeds:
            m = fit_lgbm(X.iloc[tr], y[tr], groups[tr], LGBM_CATEGORICAL, params, seed=s)
            p += m.predict_proba(X.iloc[va]) / len(seeds)
            trees.append(m.best_iteration_)
        oof[va] = p
        fold_scores.append(score(y[va], p, y[tr]))
    fs = pd.DataFrame(fold_scores)
    return fs.mean().to_dict(), fs.std().to_dict(), float(np.mean(trees)), oof


def main() -> None:
    df = load_train()
    X, y, groups = tabular_frame(df), df[TARGET].to_numpy(), df["RescuerID"].to_numpy()
    tune_folds, report_folds = make_folds(y, groups, seed=7), make_folds(y, groups, seed=42)

    rows = []
    t0 = time.time()
    keys = list(GRID)
    for values in itertools.product(*GRID.values()):
        params = dict(zip(keys, values))
        mean, _, trees, _ = cv_run(X, y, groups, tune_folds, params)
        rows.append({**params, **{k: round(v, 4) for k, v in mean.items()}, "trees": trees})
    grid = pd.DataFrame(rows).sort_values("logloss")
    print(f"grid of {len(grid)} done in {time.time() - t0:.0f}s")
    print(grid.head(8).to_string(index=False))

    best = {k: (v.item() if hasattr(v, "item") else v) for k, v in grid.iloc[0][keys].to_dict().items()}
    best["num_leaves"] = int(best["num_leaves"])
    best["min_child_samples"] = int(best["min_child_samples"])

    report = {}
    for name, params, seeds in [("default", {}, (0,)), ("tuned", best, (0,)),
                                ("tuned_3seeds", best, (0, 1, 2))]:
        mean, std, trees, _ = cv_run(X, y, groups, report_folds, params, seeds)
        report[name] = {"params": params, "seeds": list(seeds), "avg_trees": round(trees, 1),
                        "mean": {k: round(v, 4) for k, v in mean.items()},
                        "std": {k: round(v, 4) for k, v in std.items()}}
        m = report[name]["mean"]
        print(f"{name:13s} logloss={m['logloss']:.4f} auc={m['auc_long_stay']:.4f} "
              f"qwk_ev={m['qwk_ev']:.4f} ece={m['ece_long_stay']:.4f} bias={m['mean_bias_long_stay']:+.4f} "
              f"trees={trees:.0f}")

    out = {"grid": GRID, "selection_split_seed": 7, "report_split_seed": 42, "best_params": best,
           "top10_on_selection_split": grid.head(10).to_dict("records"), "report_split": report}
    (REPORTS / "stay_tuning.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
