"""Duplicate and copied listings: how to spot them, and how well it works.

Two photo checks and one text check, all cheap enough to run in the browser or on a small server:

  fingerprint  256-bit difference hash of the 224x224 photo, compared in both mirror directions.
               Catches re-saved, recoloured, mirrored and captioned copies.
  look-alike   cosine similarity of the photo model's embedding (the one that scores cover
               photos, so it costs nothing extra). Catches crops and other shots of the same scene.
  text         Jaccard similarity of 5-character pieces of the description (works for Chinese too).

Tested on the Kaggle data:
  * copies that really exist (same photo in listings of different rescuers);
  * 1,200 cover photos edited the way a copier might, searched among all 14,652 covers;
  * false alarms: every cover searched among all other rescuers' covers. Flagged pairs were
    looked at by eye (see MANUAL).

Writes reports/duplicates.json: totals only, no listing ids, photos or text.
Needs artifacts/photo/adopt_mnv2_int8.npy (photo_features.py embed adopt mnv2_int8).
Run: uv run python ml/duplicates.py        (about 5 minutes on 8 cores)
     uv run python ml/duplicates.py parity (reference values for web/scripts/safeguards_check.mjs)
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys
from multiprocessing import get_context

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageOps
from scipy import sparse

from features import RAW, REPORTS, ROOT, load_train
from photo_features import PHOTO_ART, SIZE, area_weights, load_rgb, squash, to_input

HASH = 16            # HASH x HASH bits
MIN_STEP = 1.0       # brightness step (of 255) that counts; keeps flat areas from adding noise
MAX_BITS = 40        # fingerprints this close (of 256 bits) are the same photo
MIN_COSINE = 0.90    # embeddings this close are the same pet or scene
MIN_TEXT = 0.60      # share of 5-character pieces in common
MIN_TEXT_WORDS = 20  # short texts are too alike to compare
N_EDITED = 1200
MANUAL = {
    "reviewed": "2026-12-19, by eye, on this computer",
    "fingerprint_pairs_between_rescuers": 50, "fingerprint_pairs_viewed": 24, "fingerprint_same_photo": 24,
    "fingerprint_note": "the 24 least alike of the 50 pairs",
    "lookalike_pairs_viewed": 5, "lookalike_same_pet": 5,
    "lookalike_note": "all pairs at cosine 0.90+ that the fingerprint missed; between 0.885 and 0.90 real and false matches mix",
}

_WY, _WX = area_weights(SIZE, HASH), area_weights(SIZE, HASH + 1)


def fingerprint(img: np.ndarray, mirror: bool = False) -> np.ndarray:
    """Bits: is each cell clearly brighter than its left neighbour? (web twin: photo/signature.js)"""
    g = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    s = _WY @ (g[:, ::-1] if mirror else g) @ _WX.T
    return np.packbits((s[:, 1:] - s[:, :-1] > MIN_STEP).ravel())


def pieces(text: str) -> set[str]:
    t = re.sub(r"[\W_]+", " ", (text or "").lower()).strip()
    return {t[i:i + 5] for i in range(max(len(t) - 4, 0))}


# ------------------------------------------------------------------ edits a copier might make
def _crop(im, share, rng):
    w, h = im.size
    cw, ch = int(w * (1 - share)), int(h * (1 - share))
    x, y = rng.integers(0, w - cw + 1), rng.integers(0, h - ch + 1)
    return im.crop((x, y, x + cw, y + ch))


def edits(im: Image.Image, rng) -> dict[str, Image.Image]:
    w, h = im.size
    buf = io.BytesIO()
    im.resize((max(w // 2, 1), max(h // 2, 1))).save(buf, "JPEG", quality=60)
    banner = im.copy()
    ImageDraw.Draw(banner).rectangle((0, int(h * 0.82), w, h), fill=(255, 255, 255))
    shot = Image.new("RGB", (int(w * 1.1), int(h * 1.3)), (0, 0, 0))
    shot.paste(im, (int(w * 0.05), int(h * 0.15)))
    crop10 = _crop(im, 0.10, rng)
    return {"half size, strong compression": Image.open(buf).convert("RGB"),
            "brighter and more colourful": ImageEnhance.Color(ImageEnhance.Brightness(im).enhance(1.25)).enhance(1.3),
            "mirrored": ImageOps.mirror(im), "caption bar over the bottom": banner,
            "cropped 5%": _crop(im, 0.05, rng), "cropped 10%": crop10, "cropped 20%": _crop(im, 0.20, rng),
            "cropped 30%": _crop(im, 0.30, rng), "cropped 10% and mirrored": ImageOps.mirror(crop10),
            "screenshot with black borders": shot}


def _photo(pet, k=1):
    return RAW / "train_images" / f"{pet}-{k}.jpg"


def _cover(pet):
    return fingerprint(squash(load_rgb(_photo(pet))))


def _md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def _edited(args):
    seed, pet = args
    im = Image.fromarray(load_rgb(_photo(pet)))
    out = {}
    for name, e in edits(im, np.random.default_rng(seed)).items():
        x = squash(np.asarray(e))
        out[name] = (fingerprint(x), fingerprint(x, mirror=True), to_input(x, "nchw_imagenet"))
    return out


def signs(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed, axis=-1).astype(np.float32) * 2 - 1


# ------------------------------------------------------------------ text
def text_matches(df: pd.DataFrame) -> dict:
    words = df.Description.fillna("").str.split().str.len()
    d = df[words >= MIN_TEXT_WORDS].reset_index(drop=True)
    sets = [pieces(x) for x in d.Description]
    vocab: dict[str, int] = {}
    col = [vocab.setdefault(g, len(vocab)) for s in sets for g in s]
    ptr = np.cumsum([0] + [len(s) for s in sets])
    X = sparse.csr_matrix((np.ones(len(col), np.float32), col, ptr), shape=(len(sets), len(vocab)))
    size, resc = np.diff(ptr), d.RescuerID.to_numpy()
    same = cross = 0
    flagged = np.zeros(len(d), bool)
    for a in range(0, len(d), 500):
        inter = (X[a:a + 500] @ X.T).toarray()
        j = inter / (size[a:a + 500, None] + size[None, :] - inter)
        i, k = np.where(j >= MIN_TEXT)
        i = i + a
        keep = i < k
        eq = resc[i] == resc[k]
        same += int((keep & eq).sum())
        cross += int((keep & ~eq).sum())
        flagged[i[~eq]] = True
    return {"listings_compared": len(d), "pairs_same_rescuer": same, "pairs_different_rescuers": cross,
            "listings_flagged_between_rescuers": int(flagged.sum())}


def write_parity() -> None:
    folder = ROOT / "artifacts" / "parity" / "photo"
    out = []
    for c in json.loads((folder / "cases.json").read_text()):
        rgb = np.frombuffer((folder / c["file"]).read_bytes(), np.uint8).reshape(c["height"], c["width"], 3)
        img = squash(rgb)
        out.append({"file": c["file"], "f": fingerprint(img).tolist(), "m": fingerprint(img, mirror=True).tolist()})
    a, b = ("Milo turned up behind a row of shops, and has been safe since.", "MILO turned up behind a row of shops and is safe!")
    sim = len(pieces(a) & pieces(b)) / len(pieces(a) | pieces(b))
    (folder / "fingerprints.json").write_text(json.dumps({"photos": out, "text": {"a": a, "b": b, "jaccard": sim}}))
    print(f"{len(out)} fingerprints -> {folder / 'fingerprints.json'}")


def main() -> None:
    import onnxruntime as ort

    df = load_train().set_index("PetID")
    ids = pd.read_csv(PHOTO_ART / "adopt_stats.csv").iloc[:, 0].astype(str).to_numpy()
    emb = np.load(PHOTO_ART / "adopt_mnv2_int8.npy").astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    resc = df.RescuerID.loc[ids].to_numpy()
    n = len(ids)

    with get_context("spawn").Pool(os.cpu_count()) as pool:
        files = sorted((RAW / "train_images").glob("*.jpg"))
        md5 = pd.DataFrame({"pet": [f.stem.rsplit("-", 1)[0] for f in files], "md5": pool.map(_md5, files, chunksize=256)})
        md5 = md5[md5.pet.isin(df.index)].assign(rescuer=lambda t: df.RescuerID.loc[t.pet].to_numpy())
        g = md5.groupby("md5").agg(pets=("pet", "nunique"), rescuers=("rescuer", "nunique"))

        H = np.stack(pool.map(_cover, list(ids), chunksize=64))
        B = signs(H)
        # Every cover as a question: is it like any other rescuer's cover?
        near_bits, near_cos = np.empty(n), np.empty(n)
        for a in range(0, n, 1000):
            other = resc[a:a + 1000, None] != resc[None, :]
            near_bits[a:a + 1000] = np.where(other, (256 - B[a:a + 1000] @ B.T) / 2, 999).min(1)
            near_cos[a:a + 1000] = np.where(other, emb[a:a + 1000] @ emb.T, -1).max(1)

        pick = np.random.default_rng(0).choice(n, N_EDITED, replace=False)
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = os.cpu_count()
        sess = ort.InferenceSession(str(ROOT / "web/public/models/photo_mnv2_int8.onnx"), opt, providers=["CPUExecutionProvider"])
        hits: dict[str, list] = {}
        for c in range(0, N_EDITED, 60):
            part = pick[c:c + 60]
            for i, r in zip(part, pool.map(_edited, [(int(i), ids[i]) for i in part])):
                for name, (h, m, x) in r.items():
                    e = sess.run(["embedding"], {"image": x})[0][0]
                    bits = min((256 - signs(h) @ B[i]) / 2, (256 - signs(m) @ B[i]) / 2)
                    hits.setdefault(name, []).append((bits <= MAX_BITS, e @ emb[i] / np.linalg.norm(e) >= MIN_COSINE))

    found = {}
    for name, h in hits.items():
        h = np.array(h)
        found[name] = {"fingerprint": round(float(h[:, 0].mean()), 3), "lookalike": round(float(h[:, 1].mean()), 3),
                       "either": round(float(h.any(axis=1).mean()), 3)}
    flag = (near_bits <= MAX_BITS) | (near_cos >= MIN_COSINE)
    halves = pd.Series(pd.factorize(resc)[0] % 2)
    out = {
        "rule": {"fingerprint_max_bits_of_256": MAX_BITS, "lookalike_min_cosine": MIN_COSINE, "text_min_jaccard": MIN_TEXT},
        "real_repeats": {"photos": len(md5), "identical_files_in_2plus_listings": int((g.pets > 1).sum()),
                         "of_those_between_rescuers": int(((g.pets > 1) & (g.rescuers > 1)).sum())},
        "covers_flagged_between_rescuers": {
            "covers": n, "fingerprint": int((near_bits <= MAX_BITS).sum()), "lookalike_only": int((flag & (near_bits > MAX_BITS)).sum()),
            "share": round(float(flag.mean()), 4), "share_in_each_half_of_rescuers": [round(float(flag[halves == k].mean()), 4) for k in (0, 1)]},
        "manual_check": MANUAL,
        "edited_copies_found": {"copies_of_each_edit": N_EDITED, **found},
        "text": text_matches(df.reset_index()),
    }
    (REPORTS / "duplicates.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    write_parity() if sys.argv[1:] == ["parity"] else main()
