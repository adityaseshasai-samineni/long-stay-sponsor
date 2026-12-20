"""Shared data loading and feature building for the length-of-stay model.

Rule for the deployed model: every feature in BROWSER_FEATURES must be computable
in the browser from what a rescuer types into a listing form (plus the photo
count). The Google Vision / Sentiment metadata is loaded separately, only to
measure what we lose by leaving it out.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("LSS_RAW", ROOT / "data" / "raw" / "adoption"))  # override on Kaggle
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

TARGET = "AdoptionSpeed"
LONG_STAY = 4  # "not adopted after 100 days"
CLASS_LABELS = ["same day", "1-7 d", "8-30 d", "31-90 d", "100+ d"]
MIXED_BREED_ID = 307

# Raw listing-form fields.
CAT_COLS = ["Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
            "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized",
            "Health", "State"]
NUM_COLS = ["Age", "Quantity", "Fee", "VideoAmt", "PhotoAmt"]
DERIVED_COLS = ["is_mixed_breed", "has_name", "name_len", "desc_len", "desc_words",
                "n_colors", "is_free", "fee_per_pet"]
BROWSER_FEATURES = CAT_COLS + NUM_COLS + DERIVED_COLS
# High-cardinality ids that LightGBM should treat as categories, not numbers.
LGBM_CATEGORICAL = ["Breed1", "Breed2", "State"]

NO_NAME_PATTERN = r"^\s*$|no name|unnamed|not named|noname"


def load_train() -> pd.DataFrame:
    return pd.read_csv(RAW / "train" / "train.csv")


def photo_signals() -> pd.DataFrame:
    """Cover-photo appeal and image statistics per PetID, written by ml/build_photo.py or
    ml/score_photos.py. They are derived from the competition photos, so they are not in
    the public repository."""
    found = [p for p in (ROOT / "artifacts" / "photo" / "adopt_appeal.csv",
                         ROOT / "ml" / "data" / "adopt_photo_signals.csv.gz") if p.is_file()]
    if not found:
        raise FileNotFoundError("photo scores not found: run ml/score_photos.py")
    return pd.read_csv(found[0])


def load_labels() -> dict[str, dict[int, str]]:
    breeds = pd.read_csv(RAW / "breed_labels.csv")
    states = pd.read_csv(RAW / "state_labels.csv")
    colors = pd.read_csv(RAW / "color_labels.csv")
    return {
        "breed": dict(zip(breeds.BreedID, breeds.BreedName)),
        "state": dict(zip(states.StateID, states.StateName)),
        "color": dict(zip(colors.ColorID, colors.ColorName)),
    }


def derived_features(df: pd.DataFrame) -> pd.DataFrame:
    name = df["Name"].fillna("")
    desc = df["Description"].fillna("")
    out = pd.DataFrame(index=df.index)
    out["is_mixed_breed"] = ((df.Breed1 == MIXED_BREED_ID)
                             | ((df.Breed2 > 0) & (df.Breed2 != df.Breed1))).astype(int)
    out["has_name"] = (~name.str.lower().str.contains(NO_NAME_PATTERN, regex=True)).astype(int)
    out["name_len"] = name.str.len()
    out["desc_len"] = desc.str.len()
    out["desc_words"] = desc.str.split().str.len().fillna(0).astype(int)
    out["n_colors"] = (df[["Color1", "Color2", "Color3"]] > 0).sum(axis=1)
    out["is_free"] = (df.Fee == 0).astype(int)
    out["fee_per_pet"] = df.Fee / df.Quantity.clip(lower=1)
    return out


def state_index() -> dict[int, int]:
    """Malaysian state id (e.g. 41326) -> 0..14, in state_labels.csv order. LightGBM wants
    small consecutive integers for categorical features. Unknown states map to -1 (missing)."""
    states = pd.read_csv(RAW / "state_labels.csv")
    return {int(s): i for i, s in enumerate(states.StateID)}


def tabular_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Browser-computable tabular features, in a fixed column order."""
    X = pd.concat([df[CAT_COLS + NUM_COLS], derived_features(df)], axis=1)
    X["State"] = df["State"].map(state_index()).fillna(-1).astype(int)
    return X[BROWSER_FEATURES]


def descriptions(df: pd.DataFrame) -> pd.Series:
    return df["Description"].fillna("").astype(str)


def text_svd_pipeline(n_components: int = 32, max_features: int = 20000) -> Pipeline:
    """TF-IDF -> SVD. Both are linear, so the browser can redo this from a vocab + matrix."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=max_features,
                                  sublinear_tf=True, strip_accents="unicode",
                                  lowercase=True)),
        ("svd", TruncatedSVD(n_components=n_components, random_state=0)),
    ])


def calibration_segments(df: pd.DataFrame) -> pd.DataFrame:
    """0/1 indicators the calibrator may use to correct segment-level bias
    (week 1 found the model under-predicts no-photo listings and over-predicts very young pets)."""
    out = pd.DataFrame(index=df.index)
    out["seg_no_photo"] = (df.PhotoAmt == 0).astype(int)
    out["seg_age_0_2m"] = (df.Age <= 2).astype(int)
    out["seg_age_6_36m"] = ((df.Age >= 6) & (df.Age <= 36)).astype(int)
    out["seg_qty_4plus"] = (df.Quantity >= 4).astype(int)
    out["seg_cat"] = (df.Type == 2).astype(int)
    return out


def earlier_listings(df: pd.DataFrame, seed: int = 0) -> np.ndarray:
    """How many pets the rescuer had listed before each one, in a RANDOM order per rescuer.

    The data has no dates, so the true order is unknown. The rescuer's total would leak the
    future: someone who goes on to list 30 pets also had a first one. A random order avoids
    that, and is right on average if the order says nothing about the wait. It assumes no more
    than that, but that can't be checked here. ml/need_score.py repeats it with ten orders."""
    r = pd.Series(np.random.default_rng(seed).random(len(df)), index=df.index)
    return r.groupby(df["RescuerID"]).rank(method="first").to_numpy().astype(int) - 1


def history_segments(earlier) -> pd.DataFrame:
    """0/1 indicators of rescuer history for the calibrator. 5-29 earlier listings is the reference."""
    e = np.asarray(earlier)
    return pd.DataFrame({"seg_first_listing": (e == 0).astype(int), "seg_earlier_1_4": ((e >= 1) & (e <= 4)).astype(int),
                         "seg_earlier_30plus": (e >= 30).astype(int)})


def rescuer_listing_count(df: pd.DataFrame) -> pd.Series:
    """How many listings the rescuer has posted. PetFinder.my knows this at listing
    time; tested as an optional feature only."""
    return df.groupby("RescuerID")["PetID"].transform("count").rename("rescuer_count")


def metadata_features(df: pd.DataFrame) -> pd.DataFrame:
    """Google NLP sentiment + Vision features for the first photo (NOT browser-computable)."""
    rows = []
    for pet_id in df["PetID"]:
        r = {"sent_score": np.nan, "sent_magnitude": np.nan,
             "vis_top_label_score": np.nan, "vis_crop_conf": np.nan,
             "vis_label_is_animal": np.nan}
        s = RAW / "train_sentiment" / f"{pet_id}.json"
        if s.exists():
            ds = json.loads(s.read_text())["documentSentiment"]
            r["sent_score"], r["sent_magnitude"] = ds["score"], ds["magnitude"]
        m = RAW / "train_metadata" / f"{pet_id}-1.json"
        if m.exists():
            dm = json.loads(m.read_text())
            labels = dm.get("labelAnnotations", [])
            if labels:
                r["vis_top_label_score"] = labels[0]["score"]
                r["vis_label_is_animal"] = int(labels[0]["description"] in ("dog", "cat"))
            hints = dm.get("cropHintsAnnotation", {}).get("cropHints", [])
            if hints:
                r["vis_crop_conf"] = hints[0].get("confidence", np.nan)
        rows.append(r)
    return pd.DataFrame(rows, index=df.index)
