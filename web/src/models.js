// Loads the models once. Everything is a static file next to the page.
import * as ort from "onnxruntime-web/wasm"; // CPU WebAssembly build only (no WebGPU bundle)
import { loadTextModel } from "./stay/textScores.js";
import { predictNeed, predictStay, sponsorEligibility } from "./stay/predict.js";
import { descriptionLength } from "./stay/features.js";
import { fundingGoal } from "./stay/costModel.js";
import { decodeImage, scorePixels, photoTips } from "./photo/appeal.js";
import { loadPetCheck } from "./photo/pet.js";

const base = import.meta.env.BASE_URL;
// Vite bundles the runtime's .wasm file next to our JS (no CDN, no copy step).
ort.env.wasm.numThreads = 1; // static hosts rarely send the headers threads need

const json = (p) => fetch(base + p).then((r) => {
  if (!r.ok) throw new Error(`${p}: HTTP ${r.status}`);
  return r.json();
});

let stayPromise = null;
export function loadStay() {
  stayPromise ??= (async () => {
    const [meta, cost, labels, effects] = await Promise.all([
      json("models/stay_model.meta.json"), json("models/cost_config.json"), json("data/labels.json"),
      json("data/whatif_effects.json"),
    ]);
    const [session, text] = await Promise.all([
      ort.InferenceSession.create(base + "models/stay_model.onnx"),
      meta.text_model ? json("models/" + meta.text_model).then(loadTextModel) : null,
    ]);
    return { meta, cost, labels, effects, session, text };
  })();
  return stayPromise;
}

let photoPromise = null;
export function loadPhoto() {
  photoPromise ??= (async () => {
    const [head, petCheck] = await Promise.all([json("models/photo_appeal.json"), json("models/pet_check.json").then(loadPetCheck)]);
    const session = await ort.InferenceSession.create(base + "models/" + head.backbone_file);
    return { head, session, petCheck };
  })();
  return photoPromise;
}

/** Predict for several variants of a listing at once (the listing plus what-ifs). */
export async function predict(stay, listings) {
  return predictStay(ort, stay.session, stay.meta, listings, stay.text);
}

/** Need score for the sponsor feed (standard presentation) and eligibility. */
export async function needFor(stay, listing) {
  const [need] = await predictNeed(ort, stay.session, stay.meta, [listing]);
  return { ...need, ...sponsorEligibility(listing, stay.meta) };
}

/** Description length in words (Chinese characters counted at ~1.5 per word). */
export const lengthOf = (listing) => descriptionLength(listing);

/** Funding goal for the next `horizon` days of a pet that has already waited `waited` days. */
export function goalFor(stay, listing, proba, horizon = 30, waited = 0) {
  return fundingGoal(listing, proba, { horizon, waited }, stay.cost);
}

/** Need scores for many listings at once (the donor feed). */
export async function needForAll(stay, listings) {
  const needs = await predictNeed(ort, stay.session, stay.meta, listings);
  return needs.map((n, i) => ({ ...n, ...sponsorEligibility(listings[i], stay.meta) }));
}

export async function scorePhoto(photo, file) {
  const { pixels, width, height } = await decodeImage(file);
  const res = await scorePixels(ort, photo.session, photo.head, photo.petCheck, pixels, width, height);
  return { ...res, tips: photoTips(res.stats, photo.head.tips ?? []) };
}
