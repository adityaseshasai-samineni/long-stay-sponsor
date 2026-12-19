// Checks the browser pipeline reproduces Python on every training row:
//   1. features (exact, as float32)  2. raw ONNX probabilities  3. calibrated probabilities
//   4. care-days and median day  5. funding goals (3 settings) and pooled shelter goals.
// Fixtures come from ml/build_final.py (artifacts/parity/). Run: npm run parity
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as ort from "onnxruntime-web";
import { stayFeatures } from "../src/stay/features.js";
import { predictNeed, predictStay } from "../src/stay/predict.js";
import { fundingGoal, pooledGoal } from "../src/stay/costModel.js";
import { loadTextModel, textScores } from "../src/stay/textScores.js";

const root = fileURLToPath(new URL("../../", import.meta.url));
const read = (p) => JSON.parse(readFileSync(root + p, "utf8"));

const meta = read("web/public/models/stay_model.meta.json");
const listings = read("artifacts/parity/raw_listings.json");
const py = read("artifacts/parity/python_outputs.json");

let failures = 0;
const fail = (msg) => { failures++; if (failures <= 10) console.log("  FAIL", msg); };

// 0. Text scores (when the model uses description text)
const textModel = meta.text_model ? loadTextModel(read("web/public/models/" + meta.text_model)) : null;
let texts = listings.map(() => null);
if (textModel) {
  const pyText = read("artifacts/parity/text_scores.json");
  texts = listings.map((l) => textScores(l.Description, textModel));
  const d = Math.max(...texts.map((t, i) => Math.max(...t.map((v, k) => Math.abs(v - pyText[i][k])))));
  console.log(`text scores         max |js - py| = ${d.toExponential(2)}`);
  if (d > 1e-6) fail(`text scores differ by ${d}`);
}

// 1. Features: exact for listing fields; text scores within float32 rounding.
const isText = meta.features.map((f) => f.startsWith("txt_"));
let featMismatch = 0;
listings.forEach((l, i) => {
  const js = stayFeatures(l, meta, texts[i]);
  const pyRow = Float32Array.from(py.features[i], (v) => (v === null ? NaN : v)); // null = missing
  for (let j = 0; j < js.length; j++) {
    const ok = Number.isNaN(pyRow[j]) ? Number.isNaN(js[j])
      : isText[j] ? Math.abs(js[j] - pyRow[j]) <= 1e-6 : js[j] === pyRow[j];
    if (!ok) { featMismatch++; fail(`row ${i} (${l.PetID}) feature ${meta.features[j]}: js=${js[j]} py=${pyRow[j]}`); break; }
  }
});
console.log(`features: ${listings.length - featMismatch}/${listings.length} rows match (${meta.features.length} features)`);

// 2-4. Model, calibrator, care-days
ort.env.wasm.numThreads = 1;
const session = await ort.InferenceSession.create(readFileSync(root + "web/public/models/stay_model.onnx"));
const t0 = performance.now();
const res = await predictStay(ort, session, meta, listings, textModel);
const ms = performance.now() - t0;

const maxDiff = (get) => Math.max(...res.map((r, i) => get(r, i)));
const dRaw = maxDiff((r, i) => Math.max(...r.raw.map((v, k) => Math.abs(v - py.raw[i][k]))));
const dCal = maxDiff((r, i) => Math.max(...r.proba.map((v, k) => Math.abs(v - py.proba[i][k]))));
const dDays = maxDiff((r, i) => Math.abs(r.careDays90 - py.care_days_90[i]));
const dMed = maxDiff((r, i) => {
  const a = r.medianDay, b = py.median_day[i] ?? Infinity;
  return a === b ? 0 : Math.abs(a - b);
});
console.log(`raw probabilities   max |js - py| = ${dRaw.toExponential(2)}`);
console.log(`calibrated probs    max |js - py| = ${dCal.toExponential(2)}`);
console.log(`care-days (90)      max |js - py| = ${dDays.toExponential(2)} days`);
console.log(`median day          max |js - py| = ${dMed} days`);
console.log(`inference: ${listings.length} listings in ${ms.toFixed(0)} ms (${(ms / listings.length * 1000).toFixed(0)} µs each, wasm, 1 thread)`);

if (dRaw > 1e-5) fail(`raw probabilities differ by ${dRaw}`);
if (dCal > 1e-4) fail(`calibrated probabilities differ by ${dCal}`);

// 4b. Need score: the same model on the standard presentation (judge-review fix F1)
if (meta.need) {
  const need = await predictNeed(ort, session, meta, listings);
  const dNeed = Math.max(...need.map((r, i) => Math.max(...r.proba.map((v, k) => Math.abs(v - py.need_proba[i][k])))));
  console.log(`need probs          max |js - py| = ${dNeed.toExponential(2)}`);
  if (dNeed > 1e-4) fail(`need probabilities differ by ${dNeed}`);
}
if (dDays > 0.01) fail(`care-days differ by ${dDays}`);
if (dMed > 0.25) fail(`median day differs by ${dMed}`);
// 5. Cost model (inputs: Python's calibrated probabilities, so this isolates the cost port)
const costCfg = read("web/public/models/cost_config.json");
const pyCost = read("artifacts/parity/cost_outputs.json");
const settings = {
  next30: { waited: 0, horizon: 30 },
  waited45_next30: { waited: 45, horizon: 30 },
  first90_private_high_overhead: { waited: 0, horizon: 90, tier: "private", level: "high", overhead: true },
  next30_individual: { waited: 0, horizon: 30, carer: "individual" },
};
for (const [name, opts] of Object.entries(settings)) {
  let worst = 0;
  listings.forEach((l, i) => {
    const g = fundingGoal(l, py.proba[i], opts, costCfg);
    pyCost.columns.forEach((c, j) => { worst = Math.max(worst, Math.abs(g[c] - pyCost[name][i][j])); });
  });
  console.log(`cost ${name.padEnd(30)} max |js - py| = ${worst.toExponential(2)} (RM or days)`);
  if (worst > 1e-6) fail(`cost ${name} differs by ${worst}`);
}
for (const pool of pyCost.pools) {
  const goals = pool.rows.map((i) => fundingGoal(listings[i], py.proba[i], settings.next30, costCfg));
  const js = pooledGoal(goals, pool.rows.map(() => pool.rescuer), { [pool.rescuer]: pool.size }, costCfg);
  const d = Math.max(Math.abs(js.goal - pool.goal), Math.abs(js.low - pool.low), Math.abs(js.high - pool.high));
  console.log(`pooled goal, rescuer with ${String(pool.size).padStart(3)} listings: RM ${js.goal.toFixed(0)} (80%: ${js.low.toFixed(0)}-${js.high.toFixed(0)}), max |js - py| = ${d.toExponential(2)}`);
  if (d > 1e-6) fail(`pooled goal differs by ${d}`);
}

console.log(failures === 0 ? "PARITY OK" : `PARITY FAILED (${failures} problems)`);
process.exit(failures === 0 ? 0 : 1);
