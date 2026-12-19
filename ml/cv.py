"""Shared cross-validation pieces: rescuer-grouped folds, metrics, LightGBM fitting."""
from __future__ import annotations

import inspect
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from features import LONG_STAY, ROOT

warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")

ARTIFACTS = ROOT / "artifacts"
N_CLASSES = 5
SEED = 42

LGBM_PARAMS = dict(objective="multiclass", n_estimators=3000, learning_rate=0.03, num_leaves=31,
                   min_child_samples=40, colsample_bytree=0.7, subsample=0.8, subsample_freq=1,
                   reg_lambda=1.0, verbose=-1, random_state=0)


def make_folds(y: np.ndarray, groups: np.ndarray, n_splits: int = 5, seed: int = SEED):
    """Stratified by class, grouped by rescuer: no rescuer is in both train and validation.

    Same folds as scikit-learn 1.8+'s shuffled StratifiedGroupKFold. Written out here because
    older versions (Kaggle's image has one) give different, uneven folds for the same seed.
    """
    _, y_inv, y_cnt = np.unique(y, return_inverse=True, return_counts=True)
    _, g_inv, g_cnt = np.unique(groups, return_inverse=True, return_counts=True)
    per_group = np.zeros((len(g_cnt), len(y_cnt)))
    np.add.at(per_group, (g_inv, y_inv), 1)

    order = np.arange(len(g_cnt))
    np.random.RandomState(seed).shuffle(order)
    # Rescuers with the most lopsided class counts go first; ties keep the shuffled order.
    order = order[np.argsort(-np.std(per_group[order], axis=1), kind="stable")]

    per_fold = np.zeros((n_splits, len(y_cnt)))
    fold_of_group = np.empty(len(g_cnt), int)
    for g in order:
        best, best_spread, best_size = 0, np.inf, np.inf
        for f in range(n_splits):
            per_fold[f] += per_group[g]
            spread = np.mean(np.std(per_fold / y_cnt, axis=0))
            per_fold[f] -= per_group[g]
            size = per_fold[f].sum()
            if spread < best_spread or (np.isclose(spread, best_spread) and size < best_size):
                best, best_spread, best_size = f, spread, size
        per_fold[best] += per_group[g]
        fold_of_group[g] = best

    fold = fold_of_group[g_inv]
    return [(np.flatnonzero(fold != f), np.flatnonzero(fold == f)) for f in range(n_splits)]


def ev_cut_classes(proba_valid: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """Expected class value, cut into classes so the predicted class mix matches the
    training fold's mix. Uses no validation labels."""
    ev = proba_valid @ np.arange(N_CLASSES)
    prior_cum = np.cumsum(np.bincount(y_train, minlength=N_CLASSES) / len(y_train))[:-1]
    cuts = np.quantile(ev, prior_cum)
    return np.searchsorted(cuts, ev, side="right")


def ece(p: np.ndarray, y01: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error over equal-count bins."""
    bins = pd.qcut(p, n_bins, labels=False, duplicates="drop")
    t = pd.DataFrame({"p": p, "y": y01, "b": bins}).groupby("b").agg(
        pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    return float((t.n * (t.pred - t.obs).abs()).sum() / t.n.sum())


def score(y: np.ndarray, proba: np.ndarray, y_train: np.ndarray) -> dict[str, float]:
    is_long = (y == LONG_STAY).astype(int)
    p_long = proba[:, LONG_STAY]
    return {
        "qwk_argmax": cohen_kappa_score(y, proba.argmax(1), weights="quadratic"),
        "qwk_ev": cohen_kappa_score(y, ev_cut_classes(proba, y_train), weights="quadratic"),
        "logloss": log_loss(y, proba, labels=list(range(N_CLASSES))),
        "auc_long_stay": roc_auc_score(is_long, p_long),
        "brier_long_stay": float(np.mean((p_long - is_long) ** 2)),
        "ece_long_stay": ece(p_long, is_long),
        "mean_bias_long_stay": float(p_long.mean() - is_long.mean()),
    }


def fit_lgbm(X_tr: pd.DataFrame, y_tr: np.ndarray, groups_tr: np.ndarray,
             categorical: list[str] | None, params: dict | None = None, seed: int = 0):
    """LightGBM with early stopping on an inner rescuer-grouped 15% split of the training data."""
    inner_tr, inner_es = next(GroupShuffleSplit(1, test_size=0.15, random_state=SEED + seed)
                              .split(X_tr, y_tr, groups_tr))
    p = {**LGBM_PARAMS, **(params or {}), "random_state": seed}
    model = lgb.LGBMClassifier(**p)
    Xe, ye = X_tr.iloc[inner_es], y_tr[inner_es]
    # LightGBM 4.7 renamed eval_set to eval_X / eval_y; Kaggle images may carry an older one.
    new_api = "eval_X" in inspect.signature(model.fit).parameters
    model.fit(X_tr.iloc[inner_tr], y_tr[inner_tr],
              **({"eval_X": Xe, "eval_y": ye} if new_api else {"eval_set": [(Xe, ye)]}),
              categorical_feature=categorical or "auto",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return model
