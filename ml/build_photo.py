"""Build the deployed photo-appeal model and its browser parity fixture.

  * fits the ridge head on all 9,912 Pawpularity photos for the chosen backbone
  * derives photo tips (dark, blurry, low resolution...) with their measured effect
  * writes web/public/models/photo_appeal.json and copies the backbone ONNX there
  * scores the first photo of every adoption listing -> artifacts/photo/adopt_appeal.csv
  * parity fixture: raw decoded pixels + Python outputs for a sample of photos
  * decoder robustness: how much the score moves when a photo is re-encoded

Usage: uv run python build_photo.py <backbone> <mirror: yes|no>
"""
from __future__ import annotations

import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from photo_appeal import Head, load
from photo_features import (BACKBONES, EMBED_DIR, PHOTO_ART, dataset_paths, embed_one,
                            image_stats, load_rgb, sessions, squash)

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "web" / "public" / "models"
PARITY = ROOT / "artifacts" / "parity" / "photo"
REPORTS = ROOT / "reports"

TIP_TEXT = {
    ("brightness", "below"): "It looks dark. Try daylight or a spot near a window.",
    ("sharpness", "below"): "It looks blurry. Hold the phone still and tap the pet's eyes to focus.",
    ("megapixels", "below"): "It is small. Upload the original photo from your phone, not a screenshot.",
    ("contrast", "below"): "It looks flat or washed out. Avoid shooting against a bright window.",
    ("colorfulness", "below"): "It has very little colour. A plain, contrasting background helps the pet stand out.",
}


def derive_tips(stats: pd.DataFrame, y: np.ndarray, q: float = 0.10, min_effect: float = 1.0):
    """For each statistic: photos in its bottom decile vs the rest. Keep a tip only if those
    photos score lower by at least `min_effect` Pawpularity points (and say by how much)."""
    tips, table = [], []
    for (stat, side), text in TIP_TEXT.items():
        x = stats[stat].to_numpy(float)
        thr = float(np.nanquantile(x, q))
        low = x < thr
        diff = float(y[~low].mean() - y[low].mean())
        n = int(low.sum())
        # rough standard error of the difference
        se = float(np.sqrt(y[low].var() / n + y[~low].var() / (~low).sum()))
        table.append({"stat": stat, "threshold": round(thr, 5), "n_below": n,
                      "points_lower": round(diff, 2), "se": round(se, 2)})
        if diff >= min_effect and diff >= 2 * se:
            tips.append({"stat": stat, "side": side, "threshold": thr, "text": text,
                         "effect": round(diff, 1)})
    return tips, table


def write_parity(names, head_json, layout, n_paw=24, n_adopt=12, seed=0):
    PARITY.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    sess = sessions([names])[names]
    paw = dataset_paths("paw").sample(n_paw, random_state=seed)
    ado = dataset_paths("adopt").sample(n_adopt, random_state=seed)
    w = np.array(head_json["weights"])
    cases = []
    for k, row in enumerate(pd.concat([paw, ado]).itertuples()):
        rgb = load_rgb(row.path)
        h, wd, _ = rgb.shape
        fn = f"img{k:02d}.rgb"
        (PARITY / fn).write_bytes(np.ascontiguousarray(rgb).tobytes())
        img = squash(rgb)
        st = image_stats(img, (h, wd))
        e = embed_one(sess, img, layout)
        score = float(e @ w + head_json["bias"])
        if head_json["mirror"]:
            ef = embed_one(sess, img, layout, flip=True)
            score = 0.5 * (score + float(ef @ w + head_json["bias"]))
        cases.append({"file": fn, "width": wd, "height": h, "stats": st,
                      "squash_idx": (idx := rng.integers(0, img.size, 64)).tolist(),
                      "squash_sample": [float(v) for v in img.reshape(-1)[idx]],
                      "embedding": [float(v) for v in e],
                      "appeal": float(np.clip(score, 0, 100))})
    (PARITY / "cases.json").write_text(json.dumps(cases))
    print(f"parity fixture: {len(cases)} photos -> {PARITY}")


def decoder_robustness(names, head, layout, n=200, seed=1):
    """Browsers decode JPEGs with their own decoders, so pixels can differ slightly from
    PIL's. Re-encoding at quality 92 is a harsher change than that; measure the score shift."""
    sess = sessions([names])[names]
    paths = dataset_paths("paw").sample(n, random_state=seed)["path"]
    diffs = []
    for p in paths:
        rgb = load_rgb(p)
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, "JPEG", quality=92)
        rgb2 = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
        s = [head.predict(embed_one(sess, squash(x), layout)[None])[0] for x in (rgb, rgb2)]
        diffs.append(abs(s[0] - s[1]))
    d = np.array(diffs)
    return {"n": n, "median_abs_shift": round(float(np.median(d)), 3),
            "p95_abs_shift": round(float(np.quantile(d, 0.95)), 3), "max_abs_shift": round(float(d.max()), 3)}


def main(name: str, mirror: bool) -> None:
    df, stats, emb = load()
    y = df["Pawpularity"].to_numpy(float)
    X, Xf = emb[name]
    head = Head(tta=mirror).fit(X, y, Xf if mirror else None)
    layout = BACKBONES[name][3]
    tips, tip_table = derive_tips(stats, y)
    MODELS.mkdir(parents=True, exist_ok=True)
    shutil.copy(EMBED_DIR / f"{name}.onnx", MODELS / f"photo_{name}.onnx")
    res = json.loads((REPORTS / "photo_appeal.json").read_text())
    key = name + (" +mirror" if mirror else "")
    cv_row = next(r for r in res["results"] if r["model"] == key)
    head_json = {"version": "week4", "backbone": name, "backbone_file": f"photo_{name}.onnx",
                 "layout": layout, "mirror": mirror, **head.export(),
                 "tips": tips, "cv": cv_row,
                 "source": "ONNX Model Zoo (Apache-2.0); head trained on Kaggle PetFinder Pawpularity"}
    (MODELS / "photo_appeal.json").write_text(json.dumps(head_json))

    # Score adoption listings' first photos (a different dataset: no leakage).
    ids = pd.read_csv(PHOTO_ART / "adopt_stats.csv")
    A, Af = np.load(PHOTO_ART / f"adopt_{name}.npy"), np.load(PHOTO_ART / f"adopt_{name}_flip.npy")
    ok = ~np.isnan(A).any(axis=1)
    appeal = np.full(len(A), np.nan)
    appeal[ok] = head.predict(A[ok], Af[ok] if mirror else None)
    ids.rename(columns={"key": "PetID"}).assign(appeal=appeal).to_csv(PHOTO_ART / "adopt_appeal.csv", index=False)

    write_parity(name, head_json, layout)
    rob = decoder_robustness(name, head, layout)
    res["chosen"] = {"model": key, "alpha": head.alpha, "pearson": round(float(np.corrcoef(
        pd.read_csv(PHOTO_ART / "paw_oof.csv")[key], y)[0, 1]), 4),
        "onnx_mb": round((MODELS / f"photo_{name}.onnx").stat().st_size / 1e6, 2),
        "tips": tips, "tip_table": tip_table, "decoder_robustness": rob,
        "adopt_scored": int(ok.sum())}
    (REPORTS / "photo_appeal.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res["chosen"], indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] == "yes")
