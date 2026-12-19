"""Photo appeal model: predict Pawpularity (0-100) from a photo.

Pawpularity is a page-view based score and is known to be very noisy (the
Kaggle winners reached RMSE ~16.8 against ~20.6 for predicting the mean, with
large ensembles of big vision transformers). We use a small ImageNet backbone
that runs on a phone, plus a ridge head, and report honestly how much of the
signal that recovers.

Metrics (5-fold CV, OOF):
  RMSE, R^2, Spearman, and pairwise accuracy: for random photo pairs whose true
  scores differ by >= 20 points, how often the model ranks them the right way
  round. That last one is what "pick the better cover photo" needs.

Usage: uv run python photo_appeal.py   (after photo_features.py embed paw)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from photo_features import BACKBONES, EMBED_DIR, PAW, PHOTO_ART, STAT_COLS

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ALPHAS = [10, 100, 1000, 3000, 10000, 30000, 100000]
META_COLS = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group",
             "Collage", "Human", "Occlusion", "Info", "Blur"]


def pair_accuracy(y, pred, min_gap=20.0, n_pairs=200_000, seed=0) -> float:
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(y), n_pairs)
    j = rng.integers(0, len(y), n_pairs)
    m = np.abs(y[i] - y[j]) >= min_gap
    i, j = i[m], j[m]
    agree = np.sign(pred[i] - pred[j]) == np.sign(y[i] - y[j])
    ties = pred[i] == pred[j]
    return float((agree.sum() + 0.5 * ties.sum()) / len(i))


def metrics(y, pred) -> dict:
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    return {"rmse": round(rmse, 3),
            "r2": round(1 - np.mean((y - pred) ** 2) / np.var(y), 4),
            "spearman": round(float(spearmanr(y, pred).statistic), 4),
            "pair_acc_gap20": round(pair_accuracy(y, pred), 4)}


class Head:
    """Standardise -> ridge (alpha picked by inner 5-fold CV) -> clip to 0..100.
    With tta=True, training uses original + mirrored photos and prediction
    averages both."""

    def __init__(self, tta: bool = False, alphas=ALPHAS):
        self.tta, self.alphas = tta, alphas

    def _fit(self, X, y, alpha):
        mu, sd = X.mean(0), X.std(0) + 1e-6
        r = Ridge(alpha=alpha).fit((X - mu) / sd, y)
        return mu, sd, r

    @staticmethod
    def _pred(model, X):
        mu, sd, r = model
        return r.predict((X - mu) / sd)

    def fit(self, X, y, Xf=None):
        Xtr, ytr = (np.vstack([X, Xf]), np.concatenate([y, y])) if self.tta else (X, y)
        inner = KFold(5, shuffle=True, random_state=1)
        scores = {a: 0.0 for a in self.alphas}
        for a_idx, b_idx in inner.split(X):
            if self.tta:
                a_idx2 = np.concatenate([a_idx, a_idx + len(X)])
            else:
                a_idx2 = a_idx
            for a in self.alphas:
                m = self._fit(Xtr[a_idx2], ytr[a_idx2], a)
                p = self.predict_raw(m, X[b_idx], None if Xf is None else Xf[b_idx])
                scores[a] += np.mean((y[b_idx] - np.clip(p, 0, 100)) ** 2)
        self.alpha = min(scores, key=scores.get)
        self.model = self._fit(Xtr, ytr, self.alpha)
        return self

    def predict_raw(self, model, X, Xf=None):
        p = self._pred(model, X)
        if self.tta and Xf is not None:
            p = 0.5 * (p + self._pred(model, Xf))
        return p

    def predict(self, X, Xf=None):
        return np.clip(self.predict_raw(self.model, X, Xf), 0, 100)

    def export(self) -> dict:
        """Fold the standardisation into the weights: score = w . x + b."""
        mu, sd, r = self.model
        w = r.coef_ / sd
        b = float(r.intercept_ - (r.coef_ * mu / sd).sum())
        return {"weights": [float(f"{v:.8g}") for v in w], "bias": float(f"{b:.10g}"),
                "alpha": self.alpha, "clip": [0, 100]}


def load():
    df = pd.read_csv(PAW / "train.csv")
    stats = pd.read_csv(PHOTO_ART / "paw_stats.csv")
    assert (stats["key"].values == df["Id"].values).all()
    emb = {k: (np.load(PHOTO_ART / f"paw_{k}.npy"), np.load(PHOTO_ART / f"paw_{k}_flip.npy"))
           for k in BACKBONES}
    return df, stats, emb


def stat_matrix(stats: pd.DataFrame) -> np.ndarray:
    X = stats[STAT_COLS].to_numpy(float)
    X[:, STAT_COLS.index("megapixels")] = np.log(X[:, STAT_COLS.index("megapixels")])
    X[:, STAT_COLS.index("aspect")] = np.log(X[:, STAT_COLS.index("aspect")])
    return X


def cv(X, y, Xf=None, tta=False, folds=None):
    oof = np.zeros(len(y))
    alphas = []
    for tr, te in folds:
        h = Head(tta=tta).fit(X[tr], y[tr], None if Xf is None else Xf[tr])
        oof[te] = h.predict(X[te], None if Xf is None else Xf[te])
        alphas.append(h.alpha)
    return oof, alphas


def main() -> None:
    df, stats, emb = load()
    y = df["Pawpularity"].to_numpy(float)
    folds = list(KFold(5, shuffle=True, random_state=42).split(y))
    rows, oofs = [], {}

    def add(name, oof, extra=None):
        per_fold = [float(np.sqrt(np.mean((y[te] - oof[te]) ** 2))) for _, te in folds]
        rows.append({"model": name, **metrics(y, oof),
                     "rmse_fold_sd": round(float(np.std(per_fold)), 3), **(extra or {})})
        oofs[name] = oof
        print(rows[-1], flush=True)

    # Baseline: predict the training-fold mean.
    base = np.zeros(len(y))
    for tr, te in folds:
        base[te] = y[tr].mean()
    add("mean", base)
    add("photo stats (6)", cv(stat_matrix(stats), y, folds=folds)[0])
    add("hand labels (12, not available in app)",
        cv(df[META_COLS].to_numpy(float), y, folds=folds)[0])
    for k in BACKBONES:
        X, Xf = emb[k]
        size = (EMBED_DIR / f"{k}.onnx").stat().st_size / 1e6
        o, a = cv(X, y, folds=folds)
        add(k, o, {"onnx_mb": round(size, 1), "alphas": a})
        o, a = cv(X, y, Xf, tta=True, folds=folds)
        add(k + " +mirror", o, {"onnx_mb": round(size, 1), "alphas": a})
    Xc = np.hstack([emb["mnv2"][0], emb["effl4"][0]])
    Xcf = np.hstack([emb["mnv2"][1], emb["effl4"][1]])
    add("mnv2+effl4 +mirror", cv(Xc, y, Xcf, tta=True, folds=folds)[0])

    res = pd.DataFrame(rows)
    out = {"n_photos": int(len(y)), "target_mean": round(float(y.mean()), 2),
           "target_sd": round(float(y.std()), 2), "share_100": round(float((y == 100).mean()), 4),
           "results": rows}
    (REPORTS / "photo_appeal.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(oofs).assign(Id=df["Id"], y=y).to_csv(PHOTO_ART / "paw_oof.csv", index=False)
    print(res.to_string())


if __name__ == "__main__":
    main()
