// Checks the browser photo pipeline reproduces Python: area-filter resize, image
// statistics, backbone embedding (onnxruntime-web) and the appeal score.
// Pixels are PIL-decoded in Python (artifacts/parity/photo/*.rgb), so this tests
// everything after JPEG decoding; decoder differences are measured separately
// (reports/photo_appeal.json, decoder_robustness). Run: npm run parity:photo
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as ort from "onnxruntime-web";
import { squash, imageStats } from "../src/photo/preprocess.js";
import { appealFromImage } from "../src/photo/appeal.js";

const root = fileURLToPath(new URL("../../", import.meta.url));
const dir = root + "artifacts/parity/photo/";
const head = JSON.parse(readFileSync(root + "web/public/models/photo_appeal.json", "utf8"));
const cases = JSON.parse(readFileSync(dir + "cases.json", "utf8"));
const session = await ort.InferenceSession.create(root + "web/public/models/" + head.backbone_file);

let worst = { squash: 0, stats: 0, emb: 0, appeal: 0 }, ms = 0;
for (const c of cases) {
  const px = new Uint8Array(readFileSync(dir + c.file));
  const t0 = performance.now();
  const img = squash(px, c.width, c.height, 3);
  const st = imageStats(img, c.width, c.height);
  const { appeal, embedding } = await appealFromImage(ort, session, head, img);
  ms += performance.now() - t0;
  c.squash_idx.forEach((k, i) => { worst.squash = Math.max(worst.squash, Math.abs(img[k] - c.squash_sample[i])); });
  for (const k of Object.keys(c.stats)) worst.stats = Math.max(worst.stats, Math.abs(st[k] - c.stats[k]));
  embedding.forEach((v, i) => { worst.emb = Math.max(worst.emb, Math.abs(v - c.embedding[i])); });
  worst.appeal = Math.max(worst.appeal, Math.abs(appeal - c.appeal));
}
console.log(`photos              ${cases.length}`);
console.log(`resized pixels      max |js - py| = ${worst.squash.toExponential(2)} (0..255 scale)`);
console.log(`image statistics    max |js - py| = ${worst.stats.toExponential(2)}`);
console.log(`embedding           max |js - py| = ${worst.emb.toExponential(2)}`);
console.log(`appeal (0-100)      max |js - py| = ${worst.appeal.toExponential(2)}`);
console.log(`time per photo      ${(ms / cases.length).toFixed(0)} ms (Node, wasm, 1 thread, incl. resize)`);
const ok = worst.squash < 1e-6 && worst.stats < 1e-6 && worst.emb < 1e-3 && worst.appeal < 0.01;
console.log(ok ? "PHOTO PARITY OK" : "PHOTO PARITY FAILED");
process.exit(ok ? 0 : 1);
