// Quick check: JS text scores vs Python (artifacts/parity/text_scores.json). Run: node scripts/text_parity.mjs
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { loadTextModel, textScores } from "../src/stay/textScores.js";

const root = fileURLToPath(new URL("../../", import.meta.url));
const read = (p) => JSON.parse(readFileSync(root + p, "utf8"));
const model = loadTextModel(read("web/public/models/text_model.json"));
const listings = read("artifacts/parity/raw_listings.json");
const py = read("artifacts/parity/text_scores.json");
let worst = 0, worstI = -1, bad = 0;
const t0 = performance.now();
listings.forEach((l, i) => {
  const js = textScores(l.Description, model);
  const d = Math.max(...js.map((v, k) => Math.abs(v - py[i][k])));
  if (d > worst) { worst = d; worstI = i; }
  if (d > 1e-5) bad++;
});
const ms = performance.now() - t0;
console.log(`text scores: max |js - py| = ${worst.toExponential(2)} (row ${worstI}), rows off by >1e-5: ${bad}/${listings.length}`);
console.log(`${(ms / listings.length * 1000).toFixed(0)} µs per description`);
if (bad) {
  const l = listings[worstI];
  console.log("worst row:", l.PetID, JSON.stringify((l.Description ?? "").slice(0, 300)));
  console.log("js", textScores(l.Description, model), "py", py[worstI]);
}
process.exit(bad ? 1 : 0);
