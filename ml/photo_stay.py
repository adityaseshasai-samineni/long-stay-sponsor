"""Does the cover photo's predicted appeal help predict adoption speed?

Same rescuer-grouped folds, tuned LightGBM and out-of-fold text scores as the
week 3 model. Arms (uncalibrated, so the comparison is about ranking signal):
  base            listing fields + description text scores (the deployed model)
  + appeal        + predicted Pawpularity of photo 1 (NaN when there is no photo)
  + appeal+stats  + brightness, contrast, sharpness, colourfulness, aspect, megapixels

The appeal head was trained on the Pawpularity photos only, so there is no leakage
from adoption outcomes into the photo score.

Usage: uv run python photo_stay.py   (after build_photo.py)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from cv import N_CLASSES, fit_lgbm, make_folds, score
from features import LGBM_CATEGORICAL, REPORTS, TARGET, descriptions, load_train, photo_signals, tabular_frame
from photo_features import PHOTO_ART, STAT_COLS
from text_model import fit_matrix, text_features

ARMS = {"base": [], "+ appeal": ["appeal"], "+ appeal+stats": ["appeal", *STAT_COLS]}


def main() -> None:
    params = json.loads((REPORTS / "stay_tuning.json").read_text())["best_params"]
    df = load_train()
    X, y, groups = tabular_frame(df), df[TARGET].to_numpy(), df["RescuerID"].to_numpy()
    photo = photo_signals().set_index("PetID")
    P = photo.reindex(df["PetID"]).reset_index(drop=True)
    T = fit_matrix(descriptions(df))[1]
    folds = make_folds(y, groups)
    rows, oof = [], {a: np.zeros((len(y), N_CLASSES)) for a in ARMS}
    for f, (tr, va) in enumerate(folds):
        Sa, Sb = text_features(T, y, groups, tr, va)
        base_a = pd.concat([X.iloc[tr].reset_index(drop=True), Sa], axis=1)
        base_b = pd.concat([X.iloc[va].reset_index(drop=True), Sb], axis=1)
        for arm, cols in ARMS.items():
            Xa = pd.concat([base_a, P.iloc[tr][cols].reset_index(drop=True)], axis=1)
            Xb = pd.concat([base_b, P.iloc[va][cols].reset_index(drop=True)], axis=1)
            m = fit_lgbm(Xa, y[tr], groups[tr], LGBM_CATEGORICAL, params)
            oof[arm][va] = m.predict_proba(Xb)
            rows.append({"fold": f, "arm": arm, **score(y[va], oof[arm][va], y[tr])})
            print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    keys = ["logloss", "auc_long_stay", "qwk_ev", "brier_long_stay"]
    summary = {}
    base = res[res.arm == "base"].set_index("fold")
    for arm in ARMS:
        r = res[res.arm == arm].set_index("fold")
        summary[arm] = {k: {"mean": round(float(r[k].mean()), 4),
                            "delta_vs_base": round(float((r[k] - base[k]).mean()), 4),
                            "folds_better": int(((r[k] - base[k]) < 0).sum() if k in ("logloss", "brier_long_stay")
                                                else ((r[k] - base[k]) > 0).sum())}
                        for k in keys}
    # Descriptive: long-stay rate by appeal tercile among listings with a photo.
    has = P["appeal"].notna().to_numpy()
    terc = pd.qcut(P.loc[has, "appeal"], 3, labels=["low", "mid", "high"])
    by_terc = (pd.Series(y[has] == 4).groupby(terc.values).mean().round(4)).to_dict()
    corr = float(np.corrcoef(P.loc[has, "appeal"], y[has])[0, 1])
    out = {"arms": summary, "long_stay_rate_by_appeal_tercile": by_terc,
           "corr_appeal_adoption_speed": round(corr, 4), "n_with_photo": int(has.sum())}
    (REPORTS / "photo_stay.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
