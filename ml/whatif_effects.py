"""Honest "what could help" numbers.

The listing assistant used to re-run the stay model with, say, 5 more photos and show
the change ("72% -> 23%"). That mixes the effect of photos with everything else that
differs between rescuers who post many photos and rescuers who post none.

Here we compare listings *from the same rescuer*: a linear probability model of
"still waiting after 100 days" with rescuer fixed effects (each rescuer's own average is
removed) and controls for the pet (species, age, breed mix, size, fur, sex, health,
litter size). Standard errors are clustered by rescuer. Only rescuers with 2+ listings
inform the estimate.

This removes rescuer-level confounding (organisation, reach, habits). It does not remove
pet-level choices: a rescuer may post more photos of pets they expect to be adopted.
So these are still associations, but much less inflated ones. We report the naive
(between-rescuer) estimate next to it so the difference is visible.

Usage: uv run python whatif_effects.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from features import LONG_STAY, REPORTS, ROOT, TARGET, derived_features, load_train, photo_signals

OUT_WEB = ROOT / "web" / "public" / "data" / "whatif_effects.json"

PHOTO_BINS = [(-1, 0, "0"), (0, 2, "1-2"), (2, 4, "3-4"), (4, 8, "5-8"), (8, 1e9, "9+")]
WORD_BINS = [(-1, 19, "<20"), (19, 39, "20-39"), (39, 79, "40-79"), (79, 1e9, "80+")]
PHOTO_REF, WORD_REF = "1-2", "<20"


def binned(x, bins):
    out = np.empty(len(x), dtype=object)
    for lo, hi, name in bins:
        out[(x > lo) & (x <= hi)] = name
    return out


def design(df: pd.DataFrame):
    d = derived_features(df)
    photo = binned(df.PhotoAmt.to_numpy(), PHOTO_BINS)
    words = binned(d.desc_words.to_numpy(), WORD_BINS)
    treat = pd.DataFrame(index=df.index)
    for _, _, b in PHOTO_BINS:
        if b != PHOTO_REF:
            treat[f"photos {b}"] = (photo == b).astype(float)
    for _, _, b in WORD_BINS:
        if b != WORD_REF:
            treat[f"words {b}"] = (words == b).astype(float)
    treat["has video"] = (df.VideoAmt > 0).astype(float)
    treat["has name"] = d.has_name.astype(float)
    treat["vaccinated"] = (df.Vaccinated == 1).astype(float)
    treat["dewormed"] = (df.Dewormed == 1).astype(float)
    treat["sterilised"] = (df.Sterilized == 1).astype(float)
    treat["free adoption"] = (df.Fee == 0).astype(float)
    age = pd.cut(df.Age, [-1, 2, 5, 11, 35, 1e9], labels=["0-2", "3-5", "6-11", "12-35", "36+"])
    qty = pd.cut(df.Quantity, [0, 1, 3, 1e9], labels=["1", "2-3", "4+"])
    ctrl = pd.concat([
        pd.get_dummies(df.Type.astype(str), prefix="type", drop_first=True),
        pd.get_dummies(age, prefix="age", drop_first=True),
        pd.get_dummies(qty, prefix="qty", drop_first=True),
        pd.get_dummies(df.Health.astype(str), prefix="health", drop_first=True),
        pd.get_dummies(df.MaturitySize.astype(str), prefix="size", drop_first=True),
        pd.get_dummies(df.FurLength.astype(str), prefix="fur", drop_first=True),
        pd.get_dummies(df.Gender.astype(str), prefix="sex", drop_first=True),
        d[["is_mixed_breed"]],
    ], axis=1).astype(float)
    return treat, ctrl, photo, words


def ols_cluster(X: np.ndarray, y: np.ndarray, groups: np.ndarray):
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    codes, idx = np.unique(groups, return_inverse=True)
    S = np.zeros((len(codes), X.shape[1]))
    np.add.at(S, idx, X * u[:, None])
    G = len(codes)
    V = XtX_inv @ (S.T @ S) @ XtX_inv * G / max(G - 1, 1)
    return beta, V


def demean(A: np.ndarray, groups: np.ndarray) -> np.ndarray:
    codes, idx = np.unique(groups, return_inverse=True)
    sums = np.zeros((len(codes), A.shape[1]))
    np.add.at(sums, idx, A)
    counts = np.bincount(idx)[:, None]
    return A - (sums / counts)[idx]


def contrasts(names, beta, V, prefix, levels, ref):
    """All from -> to differences within one binned variable (pp, 95% CI)."""
    pos = {lv: (names.index(f"{prefix} {lv}") if lv != ref else None) for lv in levels}
    out = {}
    for a in levels:
        for b in levels:
            if a == b:
                continue
            g = np.zeros(len(beta))
            if pos[b] is not None:
                g[pos[b]] += 1
            if pos[a] is not None:
                g[pos[a]] -= 1
            est, se = float(g @ beta), float(np.sqrt(g @ V @ g))
            out[f"{a}->{b}"] = {"pp": round(100 * est, 1), "lo": round(100 * (est - 1.96 * se), 1),
                                "hi": round(100 * (est + 1.96 * se), 1)}
    return out


def main() -> None:
    df = load_train()
    y = (df[TARGET] == LONG_STAY).to_numpy(float)
    groups = df["RescuerID"].to_numpy()
    treat, ctrl, photo, words = design(df)
    names = list(treat.columns)
    A = pd.concat([treat, ctrl], axis=1).to_numpy(float)

    # Within-rescuer (fixed effects)
    Ad, yd = demean(A, groups), demean(y[:, None], groups)[:, 0]
    keep = pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy() >= 2
    b_fe, V_fe = ols_cluster(Ad[keep], yd[keep], groups[keep])
    # Naive (between and within mixed), same controls plus state
    An = np.hstack([np.ones((len(y), 1)), A,
                    pd.get_dummies(df.State.astype(str), drop_first=True).to_numpy(float)])
    b_nv, V_nv = ols_cluster(An, y, groups)
    b_nv, V_nv = b_nv[1:], V_nv[1:, 1:]

    def table(b, V):
        return {n: {"pp": round(100 * b[i], 1), "lo": round(100 * (b[i] - 1.96 * np.sqrt(V[i, i])), 1),
                    "hi": round(100 * (b[i] + 1.96 * np.sqrt(V[i, i])), 1)} for i, n in enumerate(names)}

    raw = {"photos": {b: round(float(y[photo == b].mean() * 100), 1) for _, _, b in PHOTO_BINS},
           "words": {b: round(float(y[words == b].mean() * 100), 1) for _, _, b in WORD_BINS}}
    n_resc = int(pd.Series(groups[keep]).nunique())
    out = {
        "outcome": "still waiting after 100 days (percentage points)",
        "method": "linear probability model, rescuer fixed effects, pet controls, SE clustered by rescuer",
        "n_listings_used": int(keep.sum()), "n_rescuers_used": n_resc,
        "raw_rates_pct": raw,
        "within_rescuer": table(b_fe, V_fe),
        "naive_between_rescuers": table(b_nv, V_nv),
        "photo_contrasts": contrasts(names, b_fe, V_fe, "photos", [b for *_, b in PHOTO_BINS], PHOTO_REF),
        "word_contrasts": contrasts(names, b_fe, V_fe, "words", [b for *_, b in WORD_BINS], WORD_REF),
        "photo_bins": [[lo, hi, b] for lo, hi, b in PHOTO_BINS],
        "word_bins": [[lo, hi, b] for lo, hi, b in WORD_BINS],
    }
    # Cover-photo appeal, from ml/photo_within.py (same design, appeal alone): shown next to
    # the photos so the card's movement isn't read as the effect of changing the photo.
    pw = REPORTS / "photo_within.json"
    if pw.exists():
        a = json.loads(pw.read_text())["results"]["appeal alone"]["appeal"]
        out["appeal_within"] = {"per_points": round(float(photo_signals()["appeal"].std()), 1),
                                "pp": a["within_pp"], "lo": a["within_ci"][0], "hi": a["within_ci"][1],
                                "naive_pp": a["naive_pp"]}
    (REPORTS / "whatif_effects.json").write_text(json.dumps(out, indent=2))
    OUT_WEB.parent.mkdir(parents=True, exist_ok=True)
    OUT_WEB.write_text(json.dumps({k: out[k] for k in ("within_rescuer", "photo_contrasts", "word_contrasts",
                                                        "photo_bins", "word_bins", "n_rescuers_used",
                                                        "appeal_within") if k in out}))
    print(f"listings used {keep.sum()}, rescuers {n_resc}")
    print(f"{'':16s} {'within rescuer':>22s} {'naive':>22s}")
    for n in names:
        w, v = out["within_rescuer"][n], out["naive_between_rescuers"][n]
        print(f"{n:16s} {w['pp']:6.1f} [{w['lo']:6.1f},{w['hi']:6.1f}]   {v['pp']:6.1f} [{v['lo']:6.1f},{v['hi']:6.1f}]")
    print("raw", raw)


if __name__ == "__main__":
    main()
