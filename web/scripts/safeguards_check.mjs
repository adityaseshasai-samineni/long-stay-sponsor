// Checks the safeguards: browser fingerprints match Python's, edited copies are caught and
// different photos aren't, and the limits and review rules do what they say.
// Parts 1 and 2 need artifacts/parity/photo (ml/build_photo.py, ml/duplicates.py parity,
// ml/listing_checks.py), which holds competition photos and stays on the author's computer.
// Without it (GitHub, before every deploy) those parts are skipped. Run: npm run safeguards:check
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as ort from "onnxruntime-web";
import { squash } from "../src/photo/preprocess.js";
import { appealFromImage } from "../src/photo/appeal.js";
import { compare, fingerprint, signature } from "../src/photo/signature.js";
import { findCopy, pieces, textSimilarity } from "../src/safeguards/copies.js";
import { loadPetCheck, petChance } from "../src/photo/pet.js";
import { loadTextModel } from "../src/stay/textScores.js";
import { knownShare, readable, vocabulary } from "../src/safeguards/words.js";
import { canReport, paymentLimit } from "../src/safeguards/limits.js";

const store = new Map();
globalThis.localStorage = { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, v), removeItem: (k) => store.delete(k) };
const review = await import("../src/safeguards/review.js");

const root = fileURLToPath(new URL("../../", import.meta.url)), dir = root + "artifacts/parity/photo/";
const read = (p) => JSON.parse(readFileSync(p, "utf8"));
const full = existsSync(dir + "pets.json");
const py = full ? read(dir + "fingerprints.json") : null, cases = full ? read(dir + "cases.json") : [], pets = full ? read(dir + "pets.json") : [];
const petCheck = loadPetCheck(read(root + "web/public/models/pet_check.json"));
const head = read(root + "web/public/models/photo_appeal.json");
const session = await ort.InferenceSession.create(root + "web/public/models/" + head.backbone_file);

// 1. Fingerprints equal Python's, bit for bit
let wrong = 0;
const sigs = [];
const sign = async (px, w, h) => { const img = squash(px, w, h, 3); return signature(img, (await appealFromImage(ort, session, head, img)).embedding); };
for (const [i, c] of cases.entries()) {
  const px = new Uint8Array(readFileSync(dir + c.file)), img = squash(px, c.width, c.height, 3);
  const eq = (a, b) => a.forEach((v, k) => { if (v !== b[k]) wrong++; });
  eq(fingerprint(img), py.photos[i].f); eq(fingerprint(img, true), py.photos[i].m);
  sigs.push(await sign(px, c.width, c.height));
}
assert.equal(wrong, 0, "fingerprint bytes differ from Python");
if (full) {
  const sim = textSimilarity(pieces(py.text.a), pieces(py.text.b));
  assert.ok(Math.abs(sim - py.text.jaccard) < 1e-12, "text similarity differs from Python");
  cases.forEach((c, i) => assert.ok(Math.abs(petChance(petCheck, c.embedding) - pets[i]) < 1e-5, "pet check differs from Python"));
}

// 2. A mirrored copy and a 10% crop are caught; different photos aren't
const listing = (s, rescuer, extra = {}) => ({ PetID: "x", Description: "", rescuer, signatures: [s], ...extra });
let mirrored = 0, cropped = 0, falseAlarms = 0;
for (const [i, c] of cases.entries()) {
  const px = new Uint8Array(readFileSync(dir + c.file)), w = c.width, h = c.height;
  const flip = new Uint8Array(px.length);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let k = 0; k < 3; k++) flip[(y * w + x) * 3 + k] = px[(y * w + w - 1 - x) * 3 + k];
  const x0 = Math.floor(w * 0.05), y0 = Math.floor(h * 0.05), cw = Math.floor(w * 0.9), ch = Math.floor(h * 0.9), cut = new Uint8Array(cw * ch * 3);
  for (let y = 0; y < ch; y++) cut.set(px.subarray(((y + y0) * w + x0) * 3, ((y + y0) * w + x0 + cw) * 3), y * cw * 3);
  const original = [listing(sigs[i], "a")];
  mirrored += findCopy(listing(await sign(flip, w, h), "b"), original)?.kind === "photo";
  cropped += findCopy(listing(await sign(cut, cw, ch), "b"), original)?.kind === "photo";
  for (let j = 0; j < i; j++) if (findCopy(listing(sigs[j], "b"), original)) falseAlarms++;
}
assert.equal(mirrored, cases.length); assert.ok(cropped >= cases.length - 1, `crops caught: ${cropped}`); assert.equal(falseAlarms, 0);

// A drawing of a chair is not a pet; real pet photos are
const chair = new Uint8Array(450 * 350 * 3).fill(225);
const box = (x0, y0, w, h, rgb) => { for (let y = y0; y < y0 + h; y++) for (let x = x0; x < x0 + w; x++) chair.set(rgb, (y * 450 + x) * 3); };
box(150, 30, 150, 75, [140, 95, 60]); box(150, 100, 150, 110, [120, 80, 50]); box(155, 210, 15, 110, [90, 60, 40]); box(280, 210, 15, 110, [90, 60, 40]);
const chairImg = squash(chair, 450, 350, 3), chairEmb = (await appealFromImage(ort, session, head, chairImg)).embedding;
assert.ok(petChance(petCheck, chairEmb) < petCheck.min, "the chair passed as a pet");
assert.ok(pets.filter((p) => p >= petCheck.min).length >= pets.length - 1, "real pet photos failed the pet check");
if (!full) sigs.push(signature(chairImg, chairEmb), signature(chairImg.map((v, i) => (i % 2 ? v : 255 - v)), chairEmb.map((v, i) => (i % 2 ? v : 0))));
assert.equal(compare(sigs[0], sigs[0]).bits, 0);

// Text that isn't words is caught; English, Malay and Chinese descriptions pass
const vocab = vocabulary(loadTextModel(read(root + "web/public/models/text_model.json")));
assert.equal(readable("asdf qwer zxcv uiop hjkl bnm rty fgh vbn lorem ipsum send money to account now", vocab), false);
assert.equal(readable("blah blah blah blah blah blah blah blah blah blah", vocab), false);
assert.equal(readable("Found near the market and very gentle. She eats well and is looking for a patient home.", vocab), true);
assert.equal(readable("Kucing ini dijumpai di tepi jalan, sangat manja dan sihat, mencari rumah baru.", vocab), true);
assert.equal(knownShare("这只猫很温柔，喜欢安静的地方，正在寻找新家。", vocab), null);
assert.equal(read(root + "web/public/data/demo_pets.json").pets.filter((p) => !readable(p.Description, vocab)).length, 0);

// 3. Text counts between rescuers only, and another rescuer's match comes first
const text = "This gentle cat was found near the market and has been living with us since March. She likes quiet rooms, eats well and uses the tray every time.";
const a = listing(sigs[0], "a", { Description: text }), b = listing(sigs[1], "b", { Description: text.toUpperCase() + "!!" });
assert.equal(findCopy(b, [a])?.kind, "text"); assert.equal(findCopy({ ...b, rescuer: "a" }, [a]), null);
assert.equal(findCopy(listing(sigs[0], "a"), [listing(sigs[0], "a"), listing(sigs[0], "c")]).sameRescuer, false);

// 4. Payment and report limits
const now = 1e12, pay = (minsAgo, amount = 30) => ({ at: now - minsAgo * 6e4, amount });
assert.equal(paymentLimit([1, 2, 3, 4].map((m) => pay(m)), 30, now), null);
assert.deepEqual(paymentLimit([1, 2, 3, 4, 5].map((m) => pay(m)), 30, now), { reason: "burst", minutes: 5 });
assert.equal(paymentLimit([11, 12, 13, 14, 15].map((m) => pay(m)), 30, now), null);
assert.equal(paymentLimit([100, 200, 300, 400, 500, 600, 700, 800, 900, 1000].map((m) => pay(m)), 30, now).reason, "day");
assert.equal(paymentLimit([pay(60, 4990)], 30, now).reason, "day"); assert.equal(paymentLimit([pay(1500, 4990)], 30, now), null);
assert.equal(canReport([now - 1, now - 2], now), true); assert.equal(canReport([now - 1, now - 2, now - 3], now), false);

// 5. Review queue: a report holds payouts but not the listing; a failed check holds the listing
review.addReview({ petId: "p", kind: "report" }); assert.equal(review.reviewState("p"), "reported");
review.addReview({ petId: "p", kind: "copy" }); assert.equal(review.reviewState("p"), "held");
review.decide("p", "fine"); assert.equal(review.reviewState("p"), null);
review.addReview({ petId: "p", kind: "goal" }); review.decide("p", "removed"); assert.equal(review.reviewState("p"), "removed");

if (full) console.log(`fingerprints: ${cases.length} photos identical to Python; mirrored ${mirrored}/${cases.length}, cropped 10% ${cropped}/${cases.length} caught, 0 false alarms in ${cases.length * (cases.length - 1) / 2} pairs`);
console.log(full ? "SAFEGUARDS OK" : "SAFEGUARDS OK (no photo fixtures here: parts 1 and 2 skipped)");
