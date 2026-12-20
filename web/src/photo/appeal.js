// Photo appeal: backbone embedding (ONNX) -> ridge head -> predicted Pawpularity (0-100),
// plus image statistics for photo tips. Model files come from ml/build_photo.py.
import { imageStats, squash, toInput } from "./preprocess.js";
import { signature } from "./signature.js";
import { petChance } from "./pet.js";

/** Score one squashed image. Returns { appeal, embedding }. */
export async function appealFromImage(ort, session, head, img) {
  const runOnce = async (flip) => {
    const { data, shape } = toInput(img, head.layout, flip);
    const out = await session.run({ image: new ort.Tensor("float32", data, shape) });
    return out.embedding.data;
  };
  const linear = (e) => e.reduce((s, v, k) => s + v * head.weights[k], head.bias);
  const e = await runOnce(false);
  let score = linear(e);
  if (head.mirror) score = 0.5 * (score + linear(await runOnce(true)));
  const [lo, hi] = head.clip;
  return { appeal: Math.min(Math.max(score, lo), hi), embedding: e };
}

/** Pixels -> squashed image + stats + appeal + does it show a pet (petCheck from photo/pet.js). */
export async function scorePixels(ort, session, head, petCheck, pixels, width, height, channels = 4) {
  const img = squash(pixels, width, height, channels);
  const stats = imageStats(img, width, height);
  const { appeal, embedding } = await appealFromImage(ort, session, head, img);
  return { appeal, stats, signature: signature(img, embedding), hasPet: petChance(petCheck, embedding) >= petCheck.min };
}

/** Browser only: decode a File/Blob (EXIF orientation applied) to RGBA pixels. */
export async function decodeImage(blob) {
  const bmp = await createImageBitmap(blob, { imageOrientation: "from-image" });
  const canvas = new OffscreenCanvas(bmp.width, bmp.height);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  const { data } = ctx.getImageData(0, 0, bmp.width, bmp.height);
  bmp.close();
  return { pixels: data, width: canvas.width, height: canvas.height };
}

/**
 * Photo tips from statistics. `tips` (from the head JSON) holds, per statistic, the
 * threshold below which photos score lower on average and by how much.
 */
export function photoTips(stats, tips) {
  const out = [];
  for (const t of tips) {
    const v = stats[t.stat];
    if ((t.side === "below" && v < t.threshold) || (t.side === "above" && v > t.threshold)) {
      out.push({ stat: t.stat, text: t.text, effect: t.effect });
    }
  }
  return out;
}
