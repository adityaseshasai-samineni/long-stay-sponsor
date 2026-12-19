"""Photo preprocessing, image statistics and backbone embeddings.

Everything here has an exact twin in web/src/photo/*.js, so the browser can
compute the same numbers from a photo a rescuer uploads:

* decode -> apply EXIF orientation -> RGB
* "squash" the whole photo to 224x224 with an area (box) filter. We implement
  the filter ourselves (separable weight matrices) instead of using PIL or the
  canvas, so both sides do the same arithmetic.
* simple image statistics on the 224x224 image (brightness, contrast,
  sharpness, colourfulness) used for photo tips
* a pretrained ImageNet backbone from the ONNX Model Zoo, cut just after global
  average pooling, gives a 1280-number embedding.

Usage:
    uv run python photo_features.py build-backbones
    uv run python photo_features.py embed paw      # Pawpularity photos
    uv run python photo_features.py embed adopt    # first photo of each adoption listing
"""
from __future__ import annotations

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
BACKBONE_SRC = ROOT / "data" / "backbones"
EMBED_DIR = ROOT / "artifacts" / "embed_models"
PHOTO_ART = ROOT / "artifacts" / "photo"
PAW = ROOT / "data" / "raw" / "pawpularity"
ADOPT = ROOT / "data" / "raw" / "adoption"

SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])

# name -> (zoo file, tensor to cut at, (scale, zero point) if quantized, layout)
BACKBONES = {
    "mnv2": ("mobilenetv2-12.onnx", "472", None, "nchw_imagenet"),
    "mnv2_int8": ("mobilenetv2-12-int8.onnx", "472_quantized",
                  ("464_scale", "464_zero_point"), "nchw_imagenet"),
    "effl4": ("efficientnet-lite4-11.onnx", "efficientnet-lite4/model/head/Squeeze:0",
              None, "nhwc_127"),
    "effl4_int8": ("efficientnet-lite4-11-int8.onnx",
                   "efficientnet-lite4/model/head/Squeeze:0_quantized",
                   ("efficientnet-lite4/model/head/AvgPool:0_scale",
                    "efficientnet-lite4/model/head/AvgPool:0_zero_point"), "nhwc_127"),
}
STAT_COLS = ["brightness", "contrast", "sharpness", "colorfulness",
             "aspect", "megapixels"]


# ---------------------------------------------------------------- preprocessing
def area_weights(n_in: int, n_out: int) -> np.ndarray:
    """(n_out, n_in) matrix: output pixel i averages the input interval
    [i*s, (i+1)*s), s = n_in / n_out, weighting each input pixel by overlap."""
    s = n_in / n_out
    W = np.zeros((n_out, n_in))
    for i in range(n_out):
        a, b = i * s, (i + 1) * s
        j0, j1 = int(np.floor(a)), min(int(np.ceil(b)), n_in)
        for j in range(j0, j1):
            ov = min(b, j + 1) - max(a, j)
            if ov > 0:
                W[i, j] = ov / s
    return W


def load_rgb(path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(im)


def squash(rgb: np.ndarray, size: int = SIZE) -> np.ndarray:
    """uint8 (H, W, 3) -> float64 (size, size, 3) in 0..255, area filter."""
    h, w, _ = rgb.shape
    Wy, Wx = area_weights(h, size), area_weights(w, size)
    x = rgb.astype(np.float64)
    return np.einsum("ih,hwc,jw->ijc", Wy, x, Wx, optimize=True)


def image_stats(img: np.ndarray, orig_hw: tuple[int, int]) -> dict:
    """Statistics on the 224x224 float image (0..255)."""
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    lap = (Y[:-2, 1:-1] + Y[2:, 1:-1] + Y[1:-1, :-2] + Y[1:-1, 2:]
           - 4 * Y[1:-1, 1:-1])
    rg, yb = R - G, 0.5 * (R + G) - B
    colorful = (np.sqrt(rg.std() ** 2 + yb.std() ** 2)
                + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
    h, w = orig_hw
    return {
        "brightness": Y.mean() / 255.0,
        "contrast": Y.std() / 255.0,
        "sharpness": float(np.log1p(lap.var())),
        "colorfulness": colorful / 255.0,
        "aspect": w / h,
        "megapixels": w * h / 1e6,
    }


def to_input(img: np.ndarray, layout: str, flip: bool = False) -> np.ndarray:
    """float64 (224, 224, 3) image -> float32 model input with batch dim."""
    if flip:
        img = img[:, ::-1, :]
    if layout == "nchw_imagenet":
        x = (img / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return x.transpose(2, 0, 1)[None].astype(np.float32)
    if layout == "nhwc_127":
        return ((img - 127.0) / 128.0)[None].astype(np.float32)
    raise ValueError(layout)


def prep(path):
    """Worker: path -> (224 image float32, stats) or None if unreadable."""
    try:
        rgb = load_rgb(path)
    except Exception:  # noqa: BLE001 - a broken JPEG is a missing photo
        return None
    img = squash(rgb)
    return img.astype(np.float32), image_stats(img, rgb.shape[:2])


# -------------------------------------------------------------- embedding models
def build_backbones() -> None:
    """Cut each zoo model after global pooling -> artifacts/embed_models/<name>.onnx
    with input "image" (batch dim symbolic) and output "embedding" (N, 1280)."""
    import onnx  # only needed here, so reading photo signals works without onnx
    from onnx import helper

    EMBED_DIR.mkdir(parents=True, exist_ok=True)
    for name, (fname, cut, qparams, _) in BACKBONES.items():
        m = onnx.load(BACKBONE_SRC / fname)
        g = m.graph
        out = cut
        if qparams:
            g.node.append(helper.make_node("DequantizeLinear", [cut, *qparams],
                                           ["embedding_dq"], name="embedding_dequant"))
            out = "embedding_dq"
        g.node.append(helper.make_node("Identity", [out], ["embedding"], name="embedding_out"))
        del g.output[:]
        g.output.append(helper.make_tensor_value_info("embedding", onnx.TensorProto.FLOAT,
                                                      ["N", 1280]))
        old_in = g.input[0].name
        g.input[0].type.tensor_type.shape.dim[0].dim_param = "N"
        # Rename the input to "image" everywhere.
        for node in g.node:
            node.input[:] = ["image" if i == old_in else i for i in node.input]
        g.input[0].name = "image"
        tmp = EMBED_DIR / f"{name}.full.onnx"
        onnx.save(m, tmp)
        onnx.utils.extract_model(str(tmp), str(EMBED_DIR / f"{name}.onnx"),
                                 ["image"], ["embedding"])
        tmp.unlink()
        size = (EMBED_DIR / f"{name}.onnx").stat().st_size
        print(f"{name}: {size / 1e6:.1f} MB")


def sessions(names):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    return {n: ort.InferenceSession(str(EMBED_DIR / f"{n}.onnx"), so,
                                    providers=["CPUExecutionProvider"]) for n in names}


def embed_one(sess, img: np.ndarray, layout: str, flip: bool = False) -> np.ndarray:
    return sess.run(["embedding"], {"image": to_input(img, layout, flip)})[0][0]


def dataset_paths(which: str) -> pd.DataFrame:
    if which == "paw":
        df = pd.read_csv(PAW / "train.csv")
        return pd.DataFrame({"key": df["Id"],
                             "path": [PAW / "train" / f"{i}.jpg" for i in df["Id"]]})
    if which == "adopt":
        df = pd.read_csv(ADOPT / "train" / "train.csv")
        paths = [ADOPT / "train_images" / f"{p}-1.jpg" for p in df["PetID"]]
        keep = [p.exists() for p in paths]
        return pd.DataFrame({"key": df["PetID"][keep].values,
                             "path": [p for p, k in zip(paths, keep) if k]})
    raise ValueError(which)


def embed(which: str, names=tuple(BACKBONES)) -> None:
    PHOTO_ART.mkdir(parents=True, exist_ok=True)
    items = dataset_paths(which)
    sess = sessions(names)
    n = len(items)
    embs = {k: np.full((n, 1280), np.nan, np.float32) for k in names}
    flips = {k: np.full((n, 1280), np.nan, np.float32) for k in names}
    stats = []
    t0 = time.time()
    batch_idx, batch_img = [], []

    def flush():
        for k in names:
            layout = BACKBONES[k][3]
            x = np.concatenate([to_input(im, layout) for im in batch_img])
            xf = np.concatenate([to_input(im, layout, flip=True) for im in batch_img])
            embs[k][batch_idx] = sess[k].run(["embedding"], {"image": x})[0]
            flips[k][batch_idx] = sess[k].run(["embedding"], {"image": xf})[0]
        batch_idx.clear()
        batch_img.clear()

    paths = list(items["path"])
    CHUNK = 512  # bounded memory: workers prepare one chunk while nothing else queues

    def results(pool):
        for c in range(0, n, CHUNK):
            yield from pool.map(prep, paths[c:c + CHUNK], chunksize=16)

    with Pool(4) as pool:
        for i, res in enumerate(results(pool)):
            if res is None:
                stats.append({c: np.nan for c in STAT_COLS})
                continue
            img, st = res
            stats.append(st)
            batch_idx.append(i)
            batch_img.append(img)
            if len(batch_idx) == 32:
                flush()
            if i % 1000 == 0:
                print(f"{which}: {i}/{n} {time.time() - t0:.0f}s", flush=True)
    if batch_idx:
        flush()
    for k in names:
        np.save(PHOTO_ART / f"{which}_{k}.npy", embs[k])
        np.save(PHOTO_ART / f"{which}_{k}_flip.npy", flips[k])
    out = pd.concat([items[["key"]].reset_index(drop=True), pd.DataFrame(stats)], axis=1)
    out.to_csv(PHOTO_ART / f"{which}_stats.csv", index=False)
    print(f"{which}: done {n} photos in {time.time() - t0:.0f}s; "
          f"unreadable {int(out['brightness'].isna().sum())}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build-backbones":
        build_backbones()
    elif cmd == "embed":
        embed(sys.argv[2], tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else tuple(BACKBONES))
    else:
        raise SystemExit(__doc__)
