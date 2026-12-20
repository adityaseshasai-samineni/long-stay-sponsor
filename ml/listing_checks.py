"""Does a new listing show a pet and read like a description? Two checks that run in the browser.

  pet     The photo network was trained on ImageNet, which has 118 dog breeds and 5 kinds of house
          cat among its 1,000 classes. Its own classifier, which we had cut off, gives the chance
          that a photo shows one of them. Shrunk to rank 256 and one byte per number.
          A listing is sent to a person when NONE of its photos reaches MIN_PET.
  words   The share of words (letters a-z, at least 8 of them) that the description model knows.
          Below MIN_KNOWN a person looks. Chinese and Tamil descriptions are not checked.

Nothing is rejected: both send the listing to the review queue. False alarms are measured on real
listings, with the vocabulary built from other rescuers' listings. There is no set of non-pet photos
in the competition data, so the catch rate comes from the pictures installed with this computer
(wallpapers, objects, people, textures) and our own charts and screenshots: a small, easy test.

Writes web/public/models/pet_check.json, reports/listing_checks.json (totals only) and reference
values for web/scripts/safeguards_check.mjs. Run: uv run python ml/listing_checks.py
"""
from __future__ import annotations

import base64
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from cv import make_folds
from features import RAW, REPORTS, ROOT, TARGET, descriptions, load_train
from photo_features import BACKBONE_SRC, PHOTO_ART, dataset_paths, embed_one, load_rgb, sessions, squash

MODELS = ROOT / "web" / "public" / "models"
RANK, MIN_PET = 256, 0.03
MIN_WORDS, MIN_KNOWN = 8, 0.5
PET = np.r_[151:269, 281:286]  # ImageNet classes: dog breeds, then tabby, tiger, Persian, Siamese, Egyptian cat
NON_PET = ["/usr/share/backgrounds", "/usr/share/pixmaps/faces", "/usr/lib/libreoffice/share/gallery/backgrounds",
           ROOT / "reports" / "figures", ROOT / "submission" / "screenshots"]
HAS_A_PET = {"cat.jpg"}  # looked at by eye
NONSENSE = ["asdf qwer zxcv uiop hjkl bnm rty fgh vbn lorem ipsum send money to account now",
            "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor",
            "blah blah blah blah blah blah blah blah blah blah", "aaa bbb ccc ddd eee fff ggg hhh iii jjj"]


# ---------------------------------------------------------------- pet in the photo
def classifier() -> tuple[np.ndarray, np.ndarray]:
    import onnx
    from onnx import numpy_helper
    g = onnx.load(BACKBONE_SRC / "mobilenetv2-12.onnx").graph
    w = {i.name: i for i in g.initializer}
    last = [n for n in g.node if n.op_type == "Gemm"][-1]
    return numpy_helper.to_array(w[last.input[1]]).astype(float), numpy_helper.to_array(w[last.input[2]]).astype(float)


def bytes_of(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each row as int8 times a scale."""
    scale = np.abs(m).max(1) / 127
    return np.round(m / scale[:, None]).astype(np.int8), scale


def shrink(W, b) -> dict:
    """W x = L (R x) + mean(W) x; the last part is the same for every class, so softmax ignores it."""
    U, s, V = np.linalg.svd(W - W.mean(0), full_matrices=False)
    R, r = bytes_of(V[:RANK])
    L, l = bytes_of((U[:, :RANK] * s[:RANK]).T)
    return {"R": R, "L": L, "scale": r * l, "bias": b}


def pet_chance(m: dict, E: np.ndarray) -> np.ndarray:
    z = (E @ m["R"].T.astype(float) * m["scale"]) @ m["L"].astype(float) + m["bias"]
    p = np.exp(z - z.max(1, keepdims=True))
    return p[:, PET].sum(1) / p.sum(1)


# ---------------------------------------------------------------- words
def latin_words(text: str) -> list[str]:
    t = "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))
    return re.findall(r"(?<![^\W_])[a-z]{2,}(?![^\W_])", t)


def known_share(text: str, vocab: set) -> float:
    w = latin_words(text)
    return float(np.mean([x in vocab for x in w])) if len(w) >= MIN_WORDS else float("nan")


def vocabulary(texts) -> set:
    """As in the shipped description model: words and word pairs in 3+ listings, the 30,000 most common."""
    v = CountVectorizer(ngram_range=(1, 2), strip_accents="unicode", min_df=3, max_features=30000).fit(texts)
    return {w for t in v.vocabulary_ for w in t.split()}


def main() -> None:
    m = shrink(*classifier())
    b64 = lambda a: base64.b64encode(a.tobytes()).decode()
    (MODELS / "pet_check.json").write_text(json.dumps({
        "source": "Classifier of MobileNetV2 (ONNX Model Zoo, Apache-2.0), rank 256", "rank": RANK, "pet": PET.tolist(),
        "min": MIN_PET, "R": b64(m["R"]), "L": b64(m["L"]), "scale": [float(f"{x:.6g}") for x in m["scale"]],
        "bias": [float(f"{x:.6g}") for x in m["bias"]]}))

    sess = sessions(["mnv2_int8"])["mnv2_int8"]
    embed = lambda p: embed_one(sess, squash(load_rgb(p)), "nchw_imagenet")
    covers = pet_chance(m, np.load(PHOTO_ART / "adopt_mnv2_int8.npy").astype(float))
    paw = pet_chance(m, np.load(PHOTO_ART / "paw_mnv2_int8.npy").astype(float))
    ids = dataset_paths("adopt")
    assert len(ids) == len(covers)
    none = 0
    for row in ids[covers < MIN_PET].itertuples():  # would any other photo of the listing pass?
        others = [p for p in Path(row.path).parent.glob(Path(row.path).name.rsplit("-", 1)[0] + "-*.jpg") if p != Path(row.path)]
        none += not any(pet_chance(m, embed(p)[None].astype(float))[0] >= MIN_PET for p in sorted(others))
    non_pet = [p for d in NON_PET for p in sorted(Path(d).rglob("*")) if p.suffix in {".jpg", ".jpeg", ".png"} and p.name not in HAS_A_PET]
    q = pet_chance(m, np.array([embed(p) for p in non_pet], float))
    texture = np.array(["libreoffice" in str(p) for p in non_pet])

    df = load_train()
    D = [str(t) for t in descriptions(df)]
    share = np.full(len(D), np.nan)
    for tr, va in make_folds(df[TARGET].to_numpy(), df["RescuerID"].to_numpy()):
        vocab = vocabulary([D[i] for i in tr])
        share[va] = [known_share(D[i], vocab) for i in va]
    checked = ~np.isnan(share)
    out = {
        "pet": {"min_chance": MIN_PET, "covers": len(covers), "covers_below": round(float((covers < MIN_PET).mean()), 4),
                "listings_with_no_photo_above": round(none / len(covers), 4),
                "pawpularity_photos": len(paw), "pawpularity_below": round(float((paw < MIN_PET).mean()), 4),
                "non_pet_pictures": len(q), "non_pet_caught": int((q < MIN_PET).sum()),
                "of_these_plain_textures_and_patterns": {"pictures": int(texture.sum()), "caught": int((q[texture] < MIN_PET).sum())},
                "file_kb": round((MODELS / "pet_check.json").stat().st_size / 1e3)},
        "words": {"min_known": MIN_KNOWN, "min_words": MIN_WORDS, "descriptions_checked": int(checked.sum()),
                  "flagged": int((share[checked] < MIN_KNOWN).sum()), "lowest_0.1%_known_share": round(float(np.nanquantile(share, .001)), 3),
                  "nonsense_examples": len(NONSENSE), "nonsense_caught": int(sum(known_share(t, vocab) < MIN_KNOWN for t in NONSENSE))},
    }
    (REPORTS / "listing_checks.json").write_text(json.dumps(out, indent=1))
    cases = ROOT / "artifacts" / "parity" / "photo" / "cases.json"
    if cases.exists():
        E = np.array([c["embedding"] for c in json.loads(cases.read_text())], float)
        (cases.parent / "pets.json").write_text(json.dumps(pet_chance(m, E).tolist()))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
