"""Week 1: length-of-stay model. Baselines vs LightGBM under rescuer-grouped CV.

Every model outputs a probability for each of the 5 AdoptionSpeed classes.
Folds: 5 stratified folds (cv.make_folds) grouped by RescuerID, so a rescuer's listings
never appear in both train and validation.

Writes:
  reports/stay_cv_results.json   per-model mean/std of every metric
  artifacts/oof_<model>.csv      out-of-fold probabilities (for analysis)
  artifacts/stay_lgbm_final.txt  final deployable model (tabular) fit on all data

Run: uv run python ml/train_stay.py
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from cv import ARTIFACTS, N_CLASSES, fit_lgbm, make_folds, score
from features import (CAT_COLS, DERIVED_COLS, LGBM_CATEGORICAL, NUM_COLS, REPORTS, TARGET,
                      descriptions, load_train, metadata_features, rescuer_listing_count,
                      tabular_frame, text_svd_pipeline)


# ---------------------------------------------------------------- models
def fit_prior(tr, va, y_tr, ctx):
    p = np.bincount(y_tr, minlength=N_CLASSES) / len(y_tr)
    return np.tile(p, (len(va), 1))


def _rule_key(df: pd.DataFrame) -> pd.Series:
    age = pd.cut(df.Age, [-1, 2, 5, 12, 36, 300], labels=False).astype(str)
    photos = pd.cut(df.PhotoAmt, [-1, 0, 2, 5, 100], labels=False).astype(str)
    return df.Type.astype(str) + "|" + age + "|" + photos


def fit_rules(tr, va, y_tr, ctx, alpha: float = 20.0):
    """Lookup table: class mix per (species, age band, photo-count band), shrunk to the prior."""
    prior = np.bincount(y_tr, minlength=N_CLASSES) / len(y_tr)
    k_tr, k_va = _rule_key(ctx["df"].iloc[tr]), _rule_key(ctx["df"].iloc[va])
    counts = pd.crosstab(k_tr.values, y_tr).reindex(columns=range(N_CLASSES), fill_value=0)
    table = (counts.values + alpha * prior) / (counts.values.sum(1, keepdims=True) + alpha)
    lookup = dict(zip(counts.index, table))
    return np.vstack([lookup.get(k, prior) for k in k_va])


def fit_logreg(tr, va, y_tr, ctx):
    num = NUM_COLS + DERIVED_COLS
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5), CAT_COLS),
        ("num", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), num),
        ("txt", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000,
                                sublinear_tf=True, strip_accents="unicode"), "Description"),
    ])
    X = ctx["X_tab"].assign(Description=ctx["desc"])
    model = Pipeline([("pre", pre), ("lr", LogisticRegression(C=0.3, max_iter=3000))])
    model.fit(X.iloc[tr], y_tr)
    return model.predict_proba(X.iloc[va])


def _with_text(tr, va, ctx):
    svd = text_svd_pipeline()
    t_tr = svd.fit_transform(ctx["desc"].iloc[tr])
    t_va = svd.transform(ctx["desc"].iloc[va])
    cols = [f"txt_{i}" for i in range(t_tr.shape[1])]
    X = ctx["X_tab"]
    X_tr = pd.concat([X.iloc[tr].reset_index(drop=True), pd.DataFrame(t_tr, columns=cols)], axis=1)
    X_va = pd.concat([X.iloc[va].reset_index(drop=True), pd.DataFrame(t_va, columns=cols)], axis=1)
    return X_tr, X_va


def make_lgbm(text: bool, categorical: bool, extra: str | None = None):
    def fit(tr, va, y_tr, ctx):
        if text:
            X_tr, X_va = _with_text(tr, va, ctx)
        else:
            X_tr = ctx["X_tab"].iloc[tr].reset_index(drop=True)
            X_va = ctx["X_tab"].iloc[va].reset_index(drop=True)
        if extra:
            E = ctx[extra]
            X_tr = pd.concat([X_tr, E.iloc[tr].reset_index(drop=True)], axis=1)
            X_va = pd.concat([X_va, E.iloc[va].reset_index(drop=True)], axis=1)
        cats = LGBM_CATEGORICAL if categorical else None
        return fit_lgbm(X_tr, y_tr, ctx["groups"][tr], cats).predict_proba(X_va)
    return fit


MODELS = {
    # name: (fit function, deployable in the browser?, description)
    "prior": (fit_prior, True, "Always predict the training class mix"),
    "rules": (fit_rules, True, "Class mix per species x age band x photo-count band"),
    "logreg": (fit_logreg, True, "Logistic regression: one-hot + scaled numerics + TF-IDF"),
    "lgbm_tab": (make_lgbm(text=False, categorical=True), True, "LightGBM, tabular features"),
    "lgbm_tab_text": (make_lgbm(text=True, categorical=True), True,
                      "LightGBM, tabular + description TF-IDF->SVD(32)"),
    "lgbm_tab_text_nocat": (make_lgbm(text=True, categorical=False), True,
                            "Same, breed/state as plain numbers (ONNX fallback)"),
    "lgbm_+rescuer": (make_lgbm(text=True, categorical=True, extra="rescuer"), True,
                      "+ rescuer listing count"),
    "lgbm_+metadata": (make_lgbm(text=True, categorical=True, extra="meta"), False,
                       "+ Google Vision/NLP metadata (not computable in browser)"),
}


def main() -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    df = load_train()
    y = df[TARGET].to_numpy()
    groups = df["RescuerID"].to_numpy()
    t0 = time.time()
    ctx = {"df": df, "X_tab": tabular_frame(df), "desc": descriptions(df), "groups": groups,
           "rescuer": rescuer_listing_count(df).to_frame(), "meta": metadata_features(df)}
    print(f"features ready in {time.time() - t0:.0f}s")

    folds = make_folds(y, groups)
    results = {}
    for name, (fit, deployable, desc) in MODELS.items():
        t0 = time.time()
        oof = np.zeros((len(df), N_CLASSES))
        fold_scores = []
        for tr, va in folds:
            oof[va] = fit(tr, va, y[tr], ctx)
            fold_scores.append(score(y[va], oof[va], y[tr]))
        fs = pd.DataFrame(fold_scores)
        results[name] = {"description": desc, "deployable": deployable,
                         "mean": fs.mean().round(4).to_dict(), "std": fs.std().round(4).to_dict()}
        pd.DataFrame(oof, columns=[f"p{k}" for k in range(N_CLASSES)]).assign(
            PetID=df.PetID, y=y).to_csv(ARTIFACTS / f"oof_{name}.csv", index=False)
        m = results[name]["mean"]
        print(f"{name:22s} qwk_argmax={m['qwk_argmax']:.3f} qwk_ev={m['qwk_ev']:.3f} "
              f"logloss={m['logloss']:.3f} auc_long={m['auc_long_stay']:.3f} "
              f"brier_long={m['brier_long_stay']:.4f}  ({time.time() - t0:.0f}s)")

    (REPORTS / "stay_cv_results.json").write_text(json.dumps(results, indent=2))

    # Final week-1 model on all data: LightGBM on the tabular listing fields. Text and
    # metadata did not beat fold-to-fold noise (see reports/stay_cv_results.json).
    X_all = ctx["X_tab"].reset_index(drop=True)
    model = fit_lgbm(X_all, y, groups, LGBM_CATEGORICAL)
    model.booster_.save_model(str(ARTIFACTS / "stay_lgbm_final.txt"))
    X_all.to_csv(ARTIFACTS / "train_features_final.csv", index=False)
    print(f"final model: {model.best_iteration_} trees, {X_all.shape[1]} features -> artifacts/")


if __name__ == "__main__":
    main()
