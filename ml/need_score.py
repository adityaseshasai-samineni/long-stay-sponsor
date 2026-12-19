"""Evaluate the need score (ml/need.py) against the full stay prediction.

Same rescuer-grouped folds, tuned LightGBM and out-of-fold text scores as the deployed
model. Within each fold the reference presentation is computed from training rows only.

Questions:
  1. How well does need alone still identify pets that waited 100+ days? (AUC)
  2. Does it stop rewarding low-effort listings? Share of the top decile that has no
     photo or < 3 photos, under the full prediction vs need; correlation with photo count.
  3. How many listings, and how many real long-stayers, pass the eligibility bar?

Usage: uv run python need_score.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from cv import N_CLASSES, fit_lgbm, make_folds
from features import LGBM_CATEGORICAL, LONG_STAY, REPORTS, TARGET, descriptions, load_train, photo_signals, tabular_frame
from need import MIN_PHOTOS, MIN_WORDS, PRESENTATION, eligible, standard_presentation, standardize
from text_model import fit_matrix, text_features


def main() -> None:
    params = json.loads((REPORTS / "stay_tuning.json").read_text())["best_params"]
    df = load_train()
    X, y, groups = tabular_frame(df), df[TARGET].to_numpy(), df["RescuerID"].to_numpy()
    # Week 5: the deployed model also uses the cover photo's predicted appeal (NaN = no photo).
    appeal = photo_signals().set_index("PetID")["appeal"]
    X["appeal"] = df["PetID"].map(appeal).to_numpy(float)
    T = fit_matrix(descriptions(df))[1]
    full = np.zeros((len(y), N_CLASSES))
    need = np.zeros((len(y), N_CLASSES))
    elig = np.zeros(len(y), bool)
    refs = []
    for tr, va in make_folds(y, groups):
        Sa, Sb = text_features(T, y, groups, tr, va)
        Xa = pd.concat([X.iloc[tr].reset_index(drop=True), Sa], axis=1)
        Xb = pd.concat([X.iloc[va].reset_index(drop=True), Sb], axis=1)
        m = fit_lgbm(Xa, y[tr], groups[tr], LGBM_CATEGORICAL, params)
        ref = standard_presentation(Xa)
        refs.append(ref)
        full[va] = m.predict_proba(Xb)
        need[va] = m.predict_proba(standardize(Xb, ref))
        elig[va] = eligible(Xb)
        print("fold done", {k: round(v, 3) for k, v in ref.items()}, flush=True)

    is_long = (y == LONG_STAY).astype(int)
    pf, pn = full[:, LONG_STAY], need[:, LONG_STAY]
    photos = X["PhotoAmt"].to_numpy()
    words = df["Description"].fillna("").str.split().str.len().fillna(0).to_numpy()

    def top_decile_mix(score):
        top = score >= np.quantile(score, 0.9)
        return {"no_photo": round(float((photos[top] == 0).mean()), 4),
                "under_3_photos": round(float((photos[top] < MIN_PHOTOS).mean()), 4),
                "under_20_words": round(float((words[top] < MIN_WORDS).mean()), 4),
                "precision_long_stay": round(float(is_long[top].mean()), 4)}

    # Gaming check on held-out rows: change only the presentation and see how scores move.
    out = {
        "auc_long_stay": {"full": round(roc_auc_score(is_long, pf), 4),
                          "need": round(roc_auc_score(is_long, pn), 4),
                          "need_within_eligible": round(roc_auc_score(is_long[elig], pn[elig]), 4)},
        "spearman_with_photo_count": {"full": round(float(spearmanr(pf, photos).statistic), 4),
                                      "need": round(float(spearmanr(pn, photos).statistic), 4)},
        "top_decile_mix": {"full": top_decile_mix(pf), "need": top_decile_mix(pn),
                           "all_listings": {"no_photo": round(float((photos == 0).mean()), 4),
                                            "under_3_photos": round(float((photos < MIN_PHOTOS).mean()), 4),
                                            "under_20_words": round(float((words < MIN_WORDS).mean()), 4),
                                            "precision_long_stay": round(float(is_long.mean()), 4)}},
        "eligibility": {"rule": f"{MIN_PHOTOS}+ photos and {MIN_WORDS}+ description words",
                        "share_of_listings": round(float(elig.mean()), 4),
                        "share_of_long_stayers": round(float(elig[is_long == 1].mean()), 4),
                        "long_stay_rate_eligible": round(float(is_long[elig].mean()), 4),
                        "long_stay_rate_not_eligible": round(float(is_long[~elig].mean()), 4)},
        "mean_p_long": {"full": round(float(pf.mean()), 4), "need": round(float(pn.mean()), 4),
                        "observed": round(float(is_long.mean()), 4)},
        "reference_presentation_per_fold": [{k: round(v, 4) for k, v in r.items()} for r in refs],
        "presentation_fields": PRESENTATION,
        "note": "Uncalibrated LightGBM probabilities, out-of-fold. Need ranks pets; the deployed "
                "app applies the calibrator to both scores.",
    }
    (REPORTS / "need_score.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame({"PetID": df["PetID"], "p_long_full": pf, "p_long_need": pn, "eligible": elig,
                  **{f"need_p{k}": need[:, k] for k in range(N_CLASSES)}}).to_csv(
        REPORTS.parent / "artifacts" / "oof_need.csv", index=False)
    print(json.dumps({k: v for k, v in out.items() if k != "reference_presentation_per_fold"}, indent=2))


if __name__ == "__main__":
    main()
