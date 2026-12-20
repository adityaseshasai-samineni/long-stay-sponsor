"""Build the deployable stay model: LightGBM (tuned) + calibrator -> ONNX + meta JSON.

1. Out-of-fold predictions on all data (rescuer-grouped) -> fit the calibrator.
2. LightGBM on all data with the tuned parameters.
3. ONNX export + meta (feature order, state index, calibrator weights) into web/public/models/.
4. Parity fixtures for web/scripts/parity.mjs into artifacts/parity/.

5. Cost config (prices + rescuer correlation) and cost parity fixtures.

Run: uv run python ml/build_final.py [calibrator] [text]
     calibrator: none | temperature | vector | vector+seg (default)
     text: yes | no (default no) - add the stacked description scores (ml/text_model.py)
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd

from calibrate_stay import EPS, Temperature, Vector
from care_days import care_days, quantile_day
from cv import ARTIFACTS, N_CLASSES, fit_lgbm, make_folds
from cost_model import export_config, write_parity_fixture
from export_onnx import export_lgbm_onnx
from features import (CAT_COLS, CLASS_LABELS, LGBM_CATEGORICAL, LONG_STAY, NUM_COLS, REPORTS, ROOT, TARGET,
                      calibration_segments, descriptions, earlier_listings, history_segments, load_train,
                      photo_signals, state_index, tabular_frame)
from need import MIN_PHOTOS, MIN_WORDS, standard_presentation, standardize, standardize_segments
from text_model import TEXT_COLS, build_browser_text_model, fit_matrix, oof_scores, scores, text_features

WEB_MODELS = ROOT / "web" / "public" / "models"
PARITY = ARTIFACTS / "parity"
RAW_FIELDS = ["PetID", "Name", "Description"] + CAT_COLS + NUM_COLS


def calibrator_as_linear(method: str, cal, seg_names: list[str]) -> dict | None:
    """Every calibrator is exported as softmax(coef @ [log(p+eps), segs] + intercept)."""
    if method == "none":
        return None
    if method == "temperature":
        coef = np.eye(N_CLASSES) / cal.t
        return {"method": method, "eps": EPS, "segments": [], "temperature": cal.t,
                "coef": coef.tolist(), "intercept": [0.0] * N_CLASSES}
    return {"method": method, "eps": EPS, "segments": seg_names if cal.use_seg else [],
            "coef": cal.lr.coef_.tolist(), "intercept": cal.lr.intercept_.tolist()}


def main(method: str = "vector+seg", text: str = "no") -> None:
    use_text = text == "yes"
    params = json.loads((REPORTS / "stay_tuning.json").read_text())["best_params"]
    df = load_train()
    X, y, groups = tabular_frame(df), df[TARGET].to_numpy(), df["RescuerID"].to_numpy()
    # Week 5: predicted appeal of photo 1 (the cover). The appeal head was trained on the
    # Pawpularity photos only, so no adoption outcome leaks in. Missing (NaN) without a photo.
    appeal = photo_signals().set_index("PetID")["appeal"]
    X["appeal"] = df["PetID"].map(appeal).to_numpy(float)
    # How many pets the rescuer listed before, in a random order (see features.earlier_listings).
    # It only enters the calibrator; the LightGBM model is unchanged.
    earlier = earlier_listings(df)
    seg_df = pd.concat([calibration_segments(df).reset_index(drop=True), history_segments(earlier)], axis=1)
    SEG = seg_df.to_numpy(float)
    all_rows = np.arange(len(y))
    if use_text:
        vecs, T = fit_matrix(descriptions(df))

    def build(a, b):
        Xa, Xb = X.iloc[a].reset_index(drop=True), X.iloc[b].reset_index(drop=True)
        if not use_text:
            return Xa, Xb
        Sa, Sb = text_features(T, y, groups, a, b)
        return pd.concat([Xa, Sa], axis=1), pd.concat([Xb, Sb], axis=1)

    # 1. OOF predictions -> calibrator
    oof = np.zeros((len(y), N_CLASSES))
    for tr, va in make_folds(y, groups):
        Xa, Xb = build(tr, va)
        oof[va] = fit_lgbm(Xa, y[tr], groups[tr], LGBM_CATEGORICAL, params).predict_proba(Xb)
    cal = None
    if method == "temperature":
        cal = Temperature().fit(oof, y)
    elif method in ("vector", "vector+seg"):
        cal = Vector(method == "vector+seg").fit(oof, y, SEG)

    # 2. Final LightGBM. With text, training rows get out-of-fold text scores; the browser
    #    computes scores from ridges fitted on all rows (exported below).
    X_train, X_deploy = X.reset_index(drop=True), X.reset_index(drop=True)
    if use_text:
        S_oof = pd.DataFrame(oof_scores(T, y, groups, all_rows), columns=TEXT_COLS)
        X_train = pd.concat([X_train, S_oof], axis=1)
        _, ridges = build_browser_text_model(descriptions(df), y, WEB_MODELS, PARITY)
        S_dep = pd.DataFrame(scores(ridges, T), columns=TEXT_COLS)
        X_deploy = pd.concat([X_deploy, S_dep], axis=1)
    else:
        (WEB_MODELS / "text_model.json").unlink(missing_ok=True)
    model = fit_lgbm(X_train, y, groups, LGBM_CATEGORICAL, params)
    booster = model.booster_
    booster.save_model(str(ARTIFACTS / "stay_lgbm_final.txt"))

    # 2b. Need score: the same model on a standard presentation.
    ref = standard_presentation(X_train)
    X_need = standardize(X_deploy, ref)
    SEG_need = standardize_segments(SEG, list(seg_df.columns))
    raw_need = booster.predict(X_need.to_numpy(np.float32))
    need_proba = cal.predict(raw_need, SEG_need) if cal is not None else raw_need
    need_meta = {
        "reference_presentation": ref,
        "min_photos": MIN_PHOTOS, "min_words": MIN_WORDS,
        # percentiles 0..100 of calibrated need P(100+ days) over the training listings:
        # the app shows "higher need than X% of listings"
        "percentiles": [float(v) for v in np.quantile(need_proba[:, LONG_STAY], np.linspace(0, 1, 101))],
    }

    # 3. ONNX + meta
    WEB_MODELS.mkdir(parents=True, exist_ok=True)
    info = export_lgbm_onnx(booster, X_deploy, WEB_MODELS / "stay_model.onnx")
    meta = {
        "version": "week10",
        "text_model": "text_model.json" if use_text else None,
        "features": list(X_deploy.columns),
        "state_index": {str(k): v for k, v in state_index().items()},
        "classes": CLASS_LABELS,
        "long_stay_class": LONG_STAY,
        "input_name": info["input_name"],
        "prob_output": info["prob_output"],
        "lgbm_params": params,
        "trees_per_class": model.best_iteration_,
        "calibrator": calibrator_as_linear(method, cal, list(seg_df.columns)),
        "onnx_parity_vs_lightgbm": info["parity_vs_lightgbm"],
        "need": need_meta,
        "nullable_features": ["appeal"],
        "photo_feature": "appeal = predicted Pawpularity (0-100) of the cover photo, from models/photo_appeal.json; NaN without a photo",
    }
    (WEB_MODELS / "stay_model.meta.json").write_text(json.dumps(meta, indent=2))

    # 4. Parity fixtures (Python is the reference)
    raw = booster.predict(X_deploy.to_numpy(np.float32))
    proba = cal.predict(raw, SEG) if cal is not None else raw
    PARITY.mkdir(parents=True, exist_ok=True)
    # rescuer_listings counts this listing too, as in the app: 1 = the rescuer's first.
    raw_df = df[RAW_FIELDS].assign(appeal=X["appeal"].to_numpy(), rescuer_listings=earlier + 1)
    listings = raw_df.astype(object).where(raw_df.notna(), None).to_dict("records")
    (PARITY / "raw_listings.json").write_text(json.dumps(listings, ensure_ascii=False))
    med = quantile_day(proba, 0.5)
    (PARITY / "python_outputs.json").write_text(json.dumps({
        # missing values (no photo -> appeal) as null: JSON has no NaN
        "features": [[None if v != v else v for v in row]
                     for row in X_deploy.to_numpy(np.float32).astype(float).tolist()],
        "raw": raw.tolist(),
        "proba": proba.tolist(),
        "care_days_90": care_days(proba, 90.0).tolist(),
        "median_day": [None if math.isinf(v) else float(v) for v in med],
        "need_proba": need_proba.tolist(),
    }))
    # 5. Cost model config + fixtures (rescuer correlation from reports/cost_model.json)
    rho = json.loads((REPORTS / "cost_model.json").read_text())["rescuer_correlation"]["rho_all"]
    export_config(rho, WEB_MODELS / "cost_config.json")
    write_parity_fixture(df, proba, rho, PARITY / "cost_outputs.json")

    print(f"params={params}  text={use_text}")
    print(f"calibrator={method}  trees/class={model.best_iteration_}  onnx={info['size_kb']} KB  "
          f"onnx-vs-lgbm max diff={info['parity_vs_lightgbm']['max_abs_diff']:.2e}")
    print(f"mean P(long stay): raw={raw[:, LONG_STAY].mean():.4f} calibrated={proba[:, LONG_STAY].mean():.4f} "
          f"observed={(y == LONG_STAY).mean():.4f} (in-sample)")


if __name__ == "__main__":
    main(*sys.argv[1:])
