"""Do the photo signals survive a within-rescuer comparison? (week 5)

Week 4 found that the cover photo's predicted appeal and 6 photo statistics improve the
stay model. Before shipping them we check whether they are just standing in for the
rescuer (same phone, same habits): a linear probability model of "still waiting after
100 days" with rescuer fixed effects and the same pet controls as whatif_effects.py.
Each photo signal is standardised, so coefficients are percentage points per 1 SD.

Usage: uv run python photo_within.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from features import LONG_STAY, REPORTS, TARGET, load_train, photo_signals
from photo_features import PHOTO_ART, STAT_COLS
from whatif_effects import demean, design, ols_cluster

SIGNALS = ["appeal", *STAT_COLS]


def main() -> None:
    df = load_train()
    ph = photo_signals().set_index("PetID").reindex(df["PetID"])
    has = ph["appeal"].notna().to_numpy()
    df, ph = df[has].reset_index(drop=True), ph[has].reset_index(drop=True)
    S = ph[SIGNALS].copy()
    S["megapixels"] = np.log(S["megapixels"])
    S["aspect"] = np.log(S["aspect"])
    S = (S - S.mean()) / S.std()
    _, ctrl, _, _ = design(df)
    y = (df[TARGET] == LONG_STAY).to_numpy(float)
    g = df["RescuerID"].to_numpy()
    rows = {}
    for label, cols in [("appeal alone", ["appeal"]), ("all signals", SIGNALS)]:
        A = pd.concat([S[cols], ctrl], axis=1).to_numpy(float)
        keep = pd.Series(g).map(pd.Series(g).value_counts()).to_numpy() >= 2
        b_fe, V_fe = ols_cluster(demean(A, g)[keep], demean(y[:, None], g)[keep, 0], g[keep])
        An = np.hstack([np.ones((len(y), 1)), A])
        b_nv, V_nv = ols_cluster(An, y, g)
        b_nv, V_nv = b_nv[1:], V_nv[1:, 1:]
        rows[label] = {c: {"within_pp": round(100 * b_fe[i], 2),
                           "within_ci": [round(100 * (b_fe[i] - 1.96 * np.sqrt(V_fe[i, i])), 2),
                                         round(100 * (b_fe[i] + 1.96 * np.sqrt(V_fe[i, i])), 2)],
                           "naive_pp": round(100 * b_nv[i], 2),
                           "naive_ci": [round(100 * (b_nv[i] - 1.96 * np.sqrt(V_nv[i, i])), 2),
                                        round(100 * (b_nv[i] + 1.96 * np.sqrt(V_nv[i, i])), 2)]}
                       for i, c in enumerate(cols)}
    out = {"outcome": "still waiting after 100 days, percentage points per 1 SD of the signal",
           "n_listings": int(len(y)), "n_rescuers_within": int(pd.Series(g).value_counts().ge(2).sum()),
           "results": rows}
    (REPORTS / "photo_within.json").write_text(json.dumps(out, indent=2))
    for label, r in rows.items():
        print("==", label)
        for c, v in r.items():
            print(f"  {c:13s} within {v['within_pp']:6.2f} {v['within_ci']}   naive {v['naive_pp']:6.2f} {v['naive_ci']}")


if __name__ == "__main__":
    main()
