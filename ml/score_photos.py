"""Score every listing's cover photo with the photo model the website ships.

Writes ml/data/adopt_photo_signals.csv.gz (PetID, image statistics, appeal), which
features.photo_signals() reads. Unlike ml/build_photo.py this needs no training step or
model download: the int8 backbone and the ridge head are in web/public/models/.

Usage: uv run python ml/score_photos.py     (set LSS_RAW if the data is elsewhere)
"""
from __future__ import annotations

import json
import os
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd

from features import RAW, ROOT, load_train
from photo_features import STAT_COLS, prep, to_input

MODELS = ROOT / "web" / "public" / "models"
OUT = ROOT / "ml" / "data" / "adopt_photo_signals.csv.gz"
CHUNK = 512  # photos held in memory at once


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")  # inherited by the worker processes
    import onnxruntime as ort

    head = json.loads((MODELS / "photo_appeal.json").read_text())
    weights, bias = np.array(head["weights"]), head["bias"]
    sess = ort.InferenceSession(str(MODELS / head["backbone_file"]), providers=["CPUExecutionProvider"])
    paths = {p: RAW / "train_images" / f"{p}-1.jpg" for p in load_train()["PetID"]}
    ids = [p for p, f in paths.items() if f.exists()]
    if not ids:
        raise FileNotFoundError(f"no photos under {RAW / 'train_images'}")
    rows, t0 = [], time.time()
    with get_context("spawn").Pool(os.cpu_count()) as pool:
        for c in range(0, len(ids), CHUNK):
            part = ids[c:c + CHUNK]
            done = [(i, r) for i, r in zip(part, pool.map(prep, [paths[i] for i in part], chunksize=16)) if r]
            for b in range(0, len(done), 32):
                batch = done[b:b + 32]
                x = np.concatenate([to_input(img, head["layout"]) for _, (img, _) in batch])
                e = sess.run(["embedding"], {"image": x})[0]
                appeal = np.clip(e.astype(float) @ weights + bias, 0, 100)
                rows += [{"PetID": i, **st, "appeal": a} for (i, (_, st)), a in zip(batch, appeal)]
    out = pd.DataFrame(rows)[["PetID", *STAT_COLS, "appeal"]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(OUT, index=False)
    print(f"scored {len(out):,} cover photos in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
