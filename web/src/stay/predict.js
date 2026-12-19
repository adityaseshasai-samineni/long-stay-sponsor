// Stay-model inference in the browser: features -> ONNX LightGBM -> calibrator -> care-days.
import { calibrationSegments, descriptionLength, stayFeatures } from "./features.js";
import { careDays, quantileDay } from "./careDays.js";
import { textScores } from "./textScores.js";

/** Calibrator: multinomial logistic regression on [log(p + eps), segment indicators]. */
export function calibrate(raw, segs, cal) {
  const x = [...Array.from(raw, (v) => Math.log(v + cal.eps)), ...segs];
  const z = cal.coef.map((row, k) => row.reduce((acc, w, j) => acc + w * x[j], cal.intercept[k]));
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / sum);
}

/**
 * Batch prediction. `ort` is the onnxruntime-web module, `session` an InferenceSession,
 * `textModel` the result of loadTextModel() when meta.text_model is set.
 * Returns one result per listing.
 */
export async function predictStay(ort, session, meta, listings, textModel = null) {
  if (meta.text_model && !textModel) throw new Error("this stay model needs the text model");
  const n = listings.length, d = meta.features.length;
  const X = new Float32Array(n * d);
  const texts = listings.map((l) => (meta.text_model ? textScores(l.Description, textModel) : null));
  listings.forEach((l, i) => X.set(stayFeatures(l, meta, texts[i]), i * d));
  // Fetch only the probabilities (the label output is declared with batch size 1).
  const out = await session.run({ [meta.input_name]: new ort.Tensor("float32", X, [n, d]) }, [meta.prob_output]);
  const P = out[meta.prob_output].data;
  return listings.map((l, i) => {
    const raw = Array.from(P.subarray(i * 5, i * 5 + 5));
    const p = meta.calibrator ? calibrate(raw, calibrationSegments(l, meta), meta.calibrator) : raw;
    return {
      text: texts[i],
      raw,
      proba: p,
      pLongStay: p[meta.long_stay_class],
      careDays90: careDays(p, 90),
      medianDay: quantileDay(p, 0.5),
    };
  });
}

/**
 * Need score: the same model on a standard presentation, so the
 * score depends on the pet and its situation, never on how much effort the listing got.
 * Used to rank the sponsor feed. Returns calibrated probabilities and a percentile.
 */
export async function predictNeed(ort, session, meta, listings) {
  const ref = meta.need.reference_presentation;
  const n = listings.length, d = meta.features.length;
  const X = new Float32Array(n * d);
  listings.forEach((l, i) => X.set(stayFeatures(l, meta, null, ref), i * d));
  const out = await session.run({ [meta.input_name]: new ort.Tensor("float32", X, [n, d]) }, [meta.prob_output]);
  const P = out[meta.prob_output].data;
  return listings.map((l, i) => {
    const raw = Array.from(P.subarray(i * 5, i * 5 + 5));
    const p = meta.calibrator ? calibrate(raw, calibrationSegments(l, meta, true), meta.calibrator) : raw;
    const pl = p[meta.long_stay_class];
    const pct = meta.need.percentiles.findIndex((q) => q >= pl);
    return { proba: p, pLongStay: pl, percentile: pct < 0 ? 100 : pct };
  });
}

/** Sponsor-feed eligibility: a minimum listing quality, so withholding effort never pays. */
export function sponsorEligibility(listing, meta) {
  const photos = listing.PhotoAmt ?? 0, words = descriptionLength(listing);
  const morePhotos = Math.max(meta.need.min_photos - photos, 0);
  const moreWords = Math.max(meta.need.min_words - words, 0);
  return { eligible: morePhotos === 0 && moreWords === 0, morePhotos, moreWords };
}
