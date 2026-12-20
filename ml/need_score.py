"""Evaluate the need score (ml/need.py), the rescuer-history correction and the feed's entry bar.

Same rescuer-grouped folds, tuned LightGBM and out-of-fold text scores as the deployed model.
Within each fold the reference presentation comes from training rows only. The calibrator is
cross-fitted on the other folds' out-of-fold predictions, so no listing is scored by a model or
calibrator that saw its rescuer.

Questions:
  1. How well does need alone still identify pets that waited 100+ days? (AUC)
  2. Does it stop rewarding low-effort listings? Share of the top tenth with no photo.
  3. Does knowing how many pets the rescuer listed before fix the bias against first listings?
     The order is random (features.earlier_listings), so this is repeated with ten orders.
  4. How many listings, and how many real long-stayers, pass different entry bars?

Writes reports/need_score.json, and artifacts/oof_need.csv and oof_cal_vector_seg_text.csv, the
predictions the cost, plan and donor studies use.
Usage: uv run python need_score.py
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import log_loss, roc_auc_score

from calibrate_stay import Vector
from cv import ARTIFACTS, N_CLASSES, ece, fit_lgbm, make_folds
from features import (LGBM_CATEGORICAL, LONG_STAY, REPORTS, TARGET, calibration_segments, descriptions, earlier_listings,
                      history_segments, load_train, photo_signals, tabular_frame)
from need import MIN_PHOTOS, MIN_WORDS, PRESENTATION, eligible, standard_presentation, standardize, standardize_segments
from text_model import fit_matrix, text_features

N_ORDERS = 10
HISTORY = {"first listing": (0, 0), "1-4 earlier": (1, 4), "5-29 earlier": (5, 29), "30+ earlier": (30, 10**9)}


def raw_predictions(df, X, y, groups, params):
    """Out-of-fold LightGBM probabilities on the listing as it is, and on the standard presentation."""
    T = fit_matrix(descriptions(df))[1]
    full, need, refs = np.zeros((len(y), N_CLASSES)), np.zeros((len(y), N_CLASSES)), []
    for tr, va in make_folds(y, groups):
        Sa, Sb = text_features(T, y, groups, tr, va)
        Xa = pd.concat([X.iloc[tr].reset_index(drop=True), Sa], axis=1)
        Xb = pd.concat([X.iloc[va].reset_index(drop=True), Sb], axis=1)
        m = fit_lgbm(Xa, y[tr], groups[tr], LGBM_CATEGORICAL, params)
        refs.append(standard_presentation(Xa))
        full[va], need[va] = m.predict_proba(Xb), m.predict_proba(standardize(Xb, refs[-1]))
    return full, need, refs


def cross_calibrate(raw_full, raw_need, y, groups, df, earlier=None):
    """Calibrated full and need predictions. `earlier` = earlier listings per pet, or None to leave history out."""
    base = calibration_segments(df)
    cols = list(base.columns)
    S_full, S_need = base.to_numpy(float), standardize_segments(base.to_numpy(float), cols)
    if earlier is not None:
        H = history_segments(earlier).to_numpy(float)
        S_full, S_need = np.hstack([S_full, H]), np.hstack([S_need, H])
    P, Q = np.zeros_like(raw_full), np.zeros_like(raw_need)
    for _, va in make_folds(y, groups):
        other = np.setdiff1d(np.arange(len(y)), va)
        cal = Vector(True).fit(raw_full[other], y[other], S_full[other])
        P[va], Q[va] = cal.predict(raw_full[va], S_full[va]), cal.predict(raw_need[va], S_need[va])
    return P, Q


def quality(P, Q, y, earlier) -> dict:
    is_long = (y == LONG_STAY).astype(int)
    p, q = P[:, LONG_STAY], Q[:, LONG_STAY]
    top = q >= np.quantile(q, 0.9)
    return {"auc_full": roc_auc_score(is_long, p), "auc_need": roc_auc_score(is_long, q), "log_loss": log_loss(y, P),
            "ece": ece(p, is_long), "top_tenth_waited_100_plus": is_long[top].mean(),
            "top_tenth_first_listings": (earlier[top] == 0).mean(),
            **{f"{k}: {n}": v[m].mean() for k, (a, b) in HISTORY.items() for m in [(earlier >= a) & (earlier <= b)]
               for n, v in (("predicted", p), ("observed", is_long))}}


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
    params = json.loads((REPORTS / "stay_tuning.json").read_text())["best_params"]
    df = load_train()
    X, y, groups = tabular_frame(df), df[TARGET].to_numpy(), df["RescuerID"].to_numpy()
    X["appeal"] = df["PetID"].map(photo_signals().set_index("PetID")["appeal"]).to_numpy(float)  # NaN = no photo
    raw_full, raw_need, refs = raw_predictions(df, X, y, groups, params)

    # History, over ten random orders. Order 0 is the one the app's calibrator and the later studies use.
    runs = {"without": [], "with": []}
    P0, Q0 = cross_calibrate(raw_full, raw_need, y, groups, df)
    for seed in range(N_ORDERS):
        e = earlier_listings(df, seed)
        Pe, Qe = cross_calibrate(raw_full, raw_need, y, groups, df, e)
        if seed == 0:
            P, Q, earlier = Pe, Qe, e
        runs["without"].append(quality(P0, Q0, y, e))
        runs["with"].append(quality(Pe, Qe, y, e))
    history = {k: {"mean": pd.DataFrame(v).mean().round(4).to_dict(),
                   "min": pd.DataFrame(v).min().round(4).to_dict(), "max": pd.DataFrame(v).max().round(4).to_dict()}
               for k, v in runs.items()}

    is_long = (y == LONG_STAY).astype(int)
    photos, words = X["PhotoAmt"].to_numpy(), X["desc_words"].to_numpy()
    elig = eligible(X)
    pf, pn = P[:, LONG_STAY], Q[:, LONG_STAY]

    def top_tenth(score):
        top = score >= np.quantile(score, 0.9)
        return {"no_photo": round(float((photos[top] == 0).mean()), 4),
                "under_3_photos": round(float((photos[top] < 3).mean()), 4),
                "under_10_words": round(float((words[top] < 10).mean()), 4),
                "precision_long_stay": round(float(is_long[top].mean()), 4)}

    def bar(a, b):
        ok = (photos >= a) & (words >= b)
        return {"photos": a, "words": b, "share_of_listings": round(float(ok.mean()), 4),
                "share_of_long_stayers": round(float(ok[is_long == 1].mean()), 4)}

    out = {
        "auc_long_stay": {"full": round(roc_auc_score(is_long, pf), 4), "need": round(roc_auc_score(is_long, pn), 4),
                          "need_within_eligible": round(roc_auc_score(is_long[elig], pn[elig]), 4)},
        "spearman_with_photo_count": {"full": round(float(spearmanr(pf, photos).statistic), 4),
                                      "need": round(float(spearmanr(pn, photos).statistic), 4)},
        "top_decile_mix": {"full": top_tenth(pf), "need": top_tenth(pn)},
        "rescuer_history": {"orders": N_ORDERS, **history,
                            "note": "Earlier listings counted in a random order per rescuer, because the data has no dates."},
        "eligibility": {"rule": f"{MIN_PHOTOS}+ photo and {MIN_WORDS}+ description words", **bar(MIN_PHOTOS, MIN_WORDS),
                        "first_version": bar(3, 20), "alternatives": [bar(1, 0), bar(1, 20), bar(2, 10), bar(3, 10)]},
        "mean_p_long": {"full": round(float(pf.mean()), 4), "need": round(float(pn.mean()), 4),
                        "observed": round(float(is_long.mean()), 4)},
        "reference_presentation_per_fold": [{k: round(v, 4) for k, v in r.items()} for r in refs],
        "presentation_fields": PRESENTATION,
        "note": "Out-of-fold LightGBM with a cross-fitted calibrator, as in the app.",
    }
    (REPORTS / "need_score.json").write_text(json.dumps(out, indent=2))
    ARTIFACTS.mkdir(exist_ok=True)
    pd.DataFrame(P, columns=[f"p{k}" for k in range(N_CLASSES)]).assign(PetID=df.PetID, y=y).to_csv(
        ARTIFACTS / "oof_cal_vector_seg_text.csv", index=False)
    pd.DataFrame({"PetID": df["PetID"], "p_long_full": pf, "p_long_need": pn, "eligible": elig, "earlier": earlier,
                  **{f"need_p{k}": Q[:, k] for k in range(N_CLASSES)}}).to_csv(ARTIFACTS / "oof_need.csv", index=False)
    print(json.dumps({k: v for k, v in out.items() if k != "reference_presentation_per_fold"}, indent=2))


if __name__ == "__main__":
    main()
