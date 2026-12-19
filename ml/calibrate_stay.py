"""Week 2: nested calibration of the stay model's probabilities.

For each outer fold, the calibrator is fitted on *inner* out-of-fold predictions
from the training fold only, then applied to the outer validation fold. So every
reported number is on data neither the model nor the calibrator saw.

Calibrators compared (all tiny and linear, so they port to the browser):
  none         raw LightGBM probabilities
  temperature  one scalar on the log-probabilities
  vector       multinomial logistic regression on the 5 log-probabilities
  vector+seg   the same plus segment indicators (no photo, age bands, 4+ pets, cat)

Writes reports/stay_calibration.json and artifacts/oof_cal_<method>.csv.
Run: uv run python ml/calibrate_stay.py '<lgbm params json>' [yes|no: add text scores]
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.linear_model import LogisticRegression

from cv import ARTIFACTS, N_CLASSES, ece, fit_lgbm, make_folds, score
from features import (LGBM_CATEGORICAL, LONG_STAY, REPORTS, TARGET, calibration_segments, descriptions,
                      load_train, tabular_frame)
from text_model import fit_matrix, text_features

EPS = 1e-6


class Temperature:
    def fit(self, P, y, seg=None):
        L = np.log(P + EPS)
        nll = lambda t: -log_softmax(L / t, axis=1)[np.arange(len(y)), y].mean()
        self.t = minimize_scalar(nll, bounds=(0.3, 3.0), method="bounded").x
        return self

    def predict(self, P, seg=None):
        return softmax(np.log(P + EPS) / self.t, axis=1)


class Vector:
    def __init__(self, use_seg: bool):
        self.use_seg = use_seg

    def _X(self, P, seg):
        X = np.log(P + EPS)
        return np.hstack([X, seg]) if self.use_seg else X

    def fit(self, P, y, seg=None):
        self.lr = LogisticRegression(C=1.0, max_iter=2000).fit(self._X(P, seg), y)
        return self

    def predict(self, P, seg=None):
        return self.lr.predict_proba(self._X(P, seg))


METHODS = {"none": None, "temperature": Temperature, "vector": lambda: Vector(False),
           "vector+seg": lambda: Vector(True)}


def segment_gaps(df, p_long, is_long) -> dict[str, float]:
    """Predicted minus observed long-stay rate, in percentage points, per watch-list segment."""
    segs = {
        "no_photo": df.PhotoAmt == 0, "age_0_2m": df.Age <= 2, "age_6_12m": df.Age.between(6, 12),
        "qty_4plus": df.Quantity >= 4, "dogs": df.Type == 1, "cats": df.Type == 2,
        "selangor": df.State == 41326, "johor": df.State == 41336,
    }
    return {k: round(float((p_long[m.values].mean() - is_long[m.values].mean()) * 100), 2)
            for k, m in segs.items()}


def main(params_json: str = "{}", text: str = "no") -> None:
    """text="yes" adds the stacked description scores (ml/text_model.py) to LightGBM's inputs.
    They are rebuilt out-of-fold inside every training set, at every nesting level."""
    params = json.loads(params_json)
    use_text = text == "yes"
    df = load_train()
    X, y, groups = tabular_frame(df), df[TARGET].to_numpy(), df["RescuerID"].to_numpy()
    SEG = calibration_segments(df).to_numpy(float)
    folds = make_folds(y, groups)
    T = fit_matrix(descriptions(df))[1] if use_text else None

    def build(a: np.ndarray, b: np.ndarray):
        """Model inputs for training rows a and prediction rows b."""
        Xa, Xb = X.iloc[a].reset_index(drop=True), X.iloc[b].reset_index(drop=True)
        if not use_text:
            return Xa, Xb
        Sa, Sb = text_features(T, y, groups, a, b)
        return pd.concat([Xa, Sa], axis=1), pd.concat([Xb, Sb], axis=1)

    oof = {m: np.zeros((len(y), N_CLASSES)) for m in METHODS}
    fold_scores = {m: [] for m in METHODS}
    for tr, va in folds:
        # Inner OOF predictions on the training fold, for fitting the calibrators.
        inner = np.zeros((len(tr), N_CLASSES))
        for itr, iva in make_folds(y[tr], groups[tr], seed=11):
            Xa, Xb = build(tr[itr], tr[iva])
            m = fit_lgbm(Xa, y[tr[itr]], groups[tr[itr]], LGBM_CATEGORICAL, params)
            inner[iva] = m.predict_proba(Xb)
        Xa, Xb = build(tr, va)
        model = fit_lgbm(Xa, y[tr], groups[tr], LGBM_CATEGORICAL, params)
        raw = model.predict_proba(Xb)
        for name, make in METHODS.items():
            if make is None:
                p = raw
            else:
                cal = make().fit(inner, y[tr], SEG[tr])
                p = cal.predict(raw, SEG[va])
            oof[name][va] = p
            fold_scores[name].append(score(y[va], p, y[tr]))

    is_long = (y == LONG_STAY).astype(int)
    results = {"lgbm_params": params, "text": use_text}
    suffix = "_text" if use_text else ""
    for name in METHODS:
        fs = pd.DataFrame(fold_scores[name])
        gaps = segment_gaps(df, oof[name][:, LONG_STAY], is_long)
        results[name] = {"mean": fs.mean().round(4).to_dict(), "std": fs.std().round(4).to_dict(),
                         "pooled_ece_long_stay": round(ece(oof[name][:, LONG_STAY], is_long), 4),
                         "segment_gap_pp": gaps,
                         "max_abs_segment_gap_pp": max(abs(v) for v in gaps.values()),
                         "per_fold": fs.round(5).to_dict("list")}
        m = results[name]["mean"]
        print(f"{name:12s} logloss={m['logloss']:.4f} brier={m['brier_long_stay']:.4f} "
              f"auc={m['auc_long_stay']:.4f} ece={results[name]['pooled_ece_long_stay']:.4f} "
              f"bias={m['mean_bias_long_stay'] * 100:+.2f}pp max_seg_gap={results[name]['max_abs_segment_gap_pp']:.1f}pp")
        print("             segment gaps (pp):", gaps)

    (REPORTS / f"stay_calibration{suffix}.json").write_text(json.dumps(results, indent=2))
    for name in METHODS:
        pd.DataFrame(oof[name], columns=[f"p{k}" for k in range(N_CLASSES)]).assign(
            PetID=df.PetID, y=y).to_csv(ARTIFACTS / f"oof_cal_{name.replace('+', '_')}{suffix}.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
