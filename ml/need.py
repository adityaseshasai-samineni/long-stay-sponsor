"""Need score and sponsor eligibility.

Problem: the stay model rightly predicts that listings with no photos or no description
wait longer. Used directly to pick whom donors see, that would reward low-effort listings
and let a rescuer game the feed by uploading less.

Fix:
  * NEED = the same stay model run on a *standard presentation*: the listing's
    presentation fields (photo and video count, name, description length and text
    scores) are replaced by fixed reference values, the medians of eligible listings.
    Need then depends only on the pet and its situation (species, age, breed, health,
    vet status, group size, fee, state, the rescuer's earlier listings), never on how much
    effort went into the listing.
  * ELIGIBILITY for the sponsor feed needs a minimum listing quality, so withholding
    photos or text can only lose exposure, never gain it. The bar is one photo and ten
    words: comparing listings by the same rescuer, having no photo costs about 13 points, but
    more photos and longer text make no clear difference (ml/whatif_effects.py). The first
    version asked for 3 photos and 20 words and shut out 58% of the pets that waited 100+ days.

The full prediction stays in the listing assistant, where it tells the rescuer what the
listing's presentation is costing them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Photo appeal (week 5) is presentation too: a darker or less flattering photo must not
# raise a pet's need, or uploading worse photos would pay.
PRESENTATION = ["PhotoAmt", "VideoAmt", "has_name", "name_len", "desc_len", "desc_words",
                "txt_ev", "txt_long", "appeal"]
MIN_PHOTOS = 1
MIN_WORDS = 10


def eligible(X: pd.DataFrame) -> np.ndarray:
    return ((X["PhotoAmt"] >= MIN_PHOTOS) & (X["desc_words"] >= MIN_WORDS)).to_numpy()


def standard_presentation(X: pd.DataFrame) -> dict[str, float]:
    """Reference presentation: medians over eligible listings (computed on training rows)."""
    E = X[eligible(X)]
    ref = {c: float(E[c].median()) for c in PRESENTATION if c in X.columns}
    ref["VideoAmt"] = 0.0
    ref["has_name"] = 1.0
    return ref


def standardize(X: pd.DataFrame, ref: dict[str, float]) -> pd.DataFrame:
    out = X.copy()
    for c, v in ref.items():
        if c in out.columns:
            out[c] = v
    return out


def standardize_segments(seg: np.ndarray, seg_cols: list[str]) -> np.ndarray:
    """Calibration segments for the standard presentation (it always has photos)."""
    out = seg.copy()
    out[:, seg_cols.index("seg_no_photo")] = 0
    return out
