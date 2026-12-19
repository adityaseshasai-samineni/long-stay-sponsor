"""Week 2: does the description text help when used as a stacked score?

A linear model on TF-IDF (word 1-2 grams + character 2-4 grams within words)
predicts two scores from the description alone: the expected AdoptionSpeed (ridge
regression) and long-stay yes/no (ridge on 0/1). For LightGBM's training rows the
scores are out-of-fold (inner rescuer-grouped CV), so LightGBM never sees text
scores fitted on the same rows. Both models are linear, so the browser can compute
them from a vocabulary and a weight vector.

The TF-IDF vocabulary/IDF is fitted once on all descriptions. It uses no labels.

Writes reports/stay_text_stack.json. Run: uv run python ml/text_stack.py
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

from cv import N_CLASSES, fit_lgbm, make_folds, score
from features import LGBM_CATEGORICAL, LONG_STAY, REPORTS, TARGET, descriptions, load_train, tabular_frame

TEXT_COLS = ["txt_ev", "txt_long"]


def text_matrix(desc: pd.Series, char: bool = True) -> sparse.csr_matrix:
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True,
                           strip_accents="unicode", lowercase=True)
    mats = [word.fit_transform(desc)]
    if char:
        chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=5, max_features=30000,
                                sublinear_tf=True, lowercase=True)
        mats.append(chars.fit_transform(desc))
    return sparse.hstack(mats).tocsr()


def fit_text_scores(T_tr, y_tr, T_ap, alpha: float) -> np.ndarray:
    out = []
    for target in (y_tr.astype(float), (y_tr == LONG_STAY).astype(float)):
        r = Ridge(alpha=alpha).fit(T_tr, target)
        out.append(r.predict(T_ap))
    return np.column_stack(out)


def stacked_text_features(T, y, groups, tr, va, alpha):
    """OOF text scores for the training rows, full-fit scores for the validation rows."""
    S_tr = np.zeros((len(tr), 2))
    for itr, iva in make_folds(y[tr], groups[tr], seed=11):
        S_tr[iva] = fit_text_scores(T[tr[itr]], y[tr[itr]], T[tr[iva]], alpha)
    S_va = fit_text_scores(T[tr], y[tr], T[va], alpha)
    return pd.DataFrame(S_tr, columns=TEXT_COLS), pd.DataFrame(S_va, columns=TEXT_COLS)


def main(params_json: str = "{}") -> None:
    params = json.loads(params_json)
    df = load_train()
    X, y, groups = tabular_frame(df), df[TARGET].to_numpy(), df["RescuerID"].to_numpy()
    folds = make_folds(y, groups)
    is_long = (y == LONG_STAY).astype(int)
    results = {"lgbm_params": params}

    for variant, char in [("word", False), ("word+char", True)]:
        t0 = time.time()
        T = text_matrix(descriptions(df), char=char)
        for alpha in (3.0, 10.0, 30.0):
            oof_text = np.zeros((len(y), 2))
            oof_tab = np.zeros((len(y), N_CLASSES))
            oof_stack = np.zeros((len(y), N_CLASSES))
            s_tab, s_stack = [], []
            for tr, va in folds:
                S_tr, S_va = stacked_text_features(T, y, groups, tr, va, alpha)
                oof_text[va] = S_va.values
                X_tr = X.iloc[tr].reset_index(drop=True)
                X_va = X.iloc[va].reset_index(drop=True)
                m_tab = fit_lgbm(X_tr, y[tr], groups[tr], LGBM_CATEGORICAL, params)
                oof_tab[va] = m_tab.predict_proba(X_va)
                m_st = fit_lgbm(pd.concat([X_tr, S_tr], axis=1), y[tr], groups[tr], LGBM_CATEGORICAL, params)
                oof_stack[va] = m_st.predict_proba(pd.concat([X_va, S_va], axis=1))
                s_tab.append(score(y[va], oof_tab[va], y[tr]))
                s_stack.append(score(y[va], oof_stack[va], y[tr]))
            key = f"{variant}_alpha{alpha:g}"
            tab, st = pd.DataFrame(s_tab), pd.DataFrame(s_stack)
            # Paired comparison: is the per-fold gain consistent?
            d_ll = (st.logloss - tab.logloss)
            d_auc = (st.auc_long_stay - tab.auc_long_stay)
            results[key] = {
                "text_only_auc_long_stay": round(roc_auc_score(is_long, oof_text[:, 1]), 4),
                "tab": tab.mean().round(4).to_dict(),
                "tab+text": st.mean().round(4).to_dict(),
                "delta_logloss_per_fold": d_ll.round(4).tolist(),
                "delta_auc_per_fold": d_auc.round(4).tolist(),
            }
            print(f"{key:20s} text-only AUC={results[key]['text_only_auc_long_stay']:.3f} | "
                  f"tab logloss={tab.logloss.mean():.4f} auc={tab.auc_long_stay.mean():.4f} | "
                  f"+text logloss={st.logloss.mean():.4f} auc={st.auc_long_stay.mean():.4f} | "
                  f"folds improved (logloss) {int((d_ll < 0).sum())}/5  ({time.time() - t0:.0f}s)")

    (REPORTS / "stay_text_stack.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
