// Precomputes the donor catalog's predictions with the SAME code the browser runs
// (src/stay/predict.js on onnxruntime-web), so the donor page never downloads the
// ONNX runtime or the models: the pets in the catalog don't change between visits.
// A pet without stored predictions (e.g. one published from the assistant) still
// works: the donor page then loads the models on demand.
//
// Run after any model or catalog rebuild: npm run catalog  (also part of npm run build)
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as ort from "onnxruntime-web";
import { predictNeed, predictStay, sponsorEligibility } from "../src/stay/predict.js";
import { loadTextModel } from "../src/stay/textScores.js";

const pub = fileURLToPath(new URL("../public/", import.meta.url));
const bytes = (p) => readFileSync(pub + p);
const read = (p) => JSON.parse(bytes(p).toString("utf8"));
const r6 = (x) => Math.round(x * 1e6) / 1e6;

const meta = read("models/stay_model.meta.json");
const files = ["models/stay_model.onnx", "models/stay_model.meta.json", meta.text_model && "models/" + meta.text_model].filter(Boolean);
const fingerprint = createHash("sha256");
for (const f of files) fingerprint.update(bytes(f));

const text = meta.text_model ? loadTextModel(read("models/" + meta.text_model)) : null;
const session = await ort.InferenceSession.create(pub + "models/stay_model.onnx");
const catalog = read("data/demo_pets.json");
const pets = catalog.pets.map(({ pred, need, ...p }) => p); // drop any stale predictions

const preds = await predictStay(ort, session, meta, pets, text);
const needs = await predictNeed(ort, session, meta, pets);
catalog.pets = pets.map((p, i) => ({
  ...p,
  pred: { proba: preds[i].proba.map(r6), pLongStay: r6(preds[i].pLongStay), medianDay: preds[i].medianDay, careDays90: r6(preds[i].careDays90) },
  need: { proba: needs[i].proba.map(r6), pLongStay: r6(needs[i].pLongStay), percentile: needs[i].percentile, ...sponsorEligibility(p, meta) },
}));
catalog.predictions = {
  note: "pred/need computed by web/scripts/precompute_catalog.mjs with the browser code",
  model_version: meta.version,
  model_sha256: fingerprint.digest("hex").slice(0, 16),
};
writeFileSync(pub + "data/demo_pets.json", JSON.stringify(catalog));
const kb = (bytes("data/demo_pets.json").length / 1024).toFixed(0);
console.log(`catalog: ${pets.length} pets, predictions from model ${meta.version} (${catalog.predictions.model_sha256}), ${kb} KB`);
