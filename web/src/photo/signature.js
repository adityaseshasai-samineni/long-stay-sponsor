// What we keep of a photo to recognise copies: a 256-bit fingerprint (twin of
// ml/duplicates.py) in both mirror directions, and the photo model's embedding, rounded to
// one byte per number. About 1.8 KB per photo; the photo can't be rebuilt from it.
import { areaWeights, SIZE } from "./preprocess.js";

const N = 16;         // N x N bits
const MIN_STEP = 1.0; // brightness step (of 255) that counts
const wy = areaWeights(SIZE, N), wx = areaWeights(SIZE, N + 1);

const toBase64 = (bytes) => btoa(String.fromCharCode(...bytes));
const fromBase64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));

/** Is each cell clearly brighter than its left neighbour? 32 bytes, first cell = highest bit. */
export function fingerprint(img, mirror = false) {
  const cells = [];
  for (const { j0: y0, w: ws } of wy) {
    for (const { j0: x0, w: vs } of wx) {
      let sum = 0;
      for (let a = 0; a < ws.length; a++) for (let b = 0; b < vs.length; b++) {
        const x = mirror ? SIZE - 1 - (x0 + b) : x0 + b, p = ((y0 + a) * SIZE + x) * 3;
        sum += ws[a] * vs[b] * (0.299 * img[p] + 0.587 * img[p + 1] + 0.114 * img[p + 2]);
      }
      cells.push(sum);
    }
  }
  const out = new Uint8Array((N * N) / 8);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const k = y * N + x;
    if (cells[y * (N + 1) + x + 1] - cells[y * (N + 1) + x] > MIN_STEP) out[k >> 3] |= 128 >> (k & 7);
  }
  return out;
}

export function signature(img, embedding) {
  const top = embedding.reduce((m, v) => Math.max(m, Math.abs(v)), 1e-9);
  const e = Int8Array.from(embedding, (v) => Math.round((127 * v) / top));
  return { f: toBase64(fingerprint(img)), m: toBase64(fingerprint(img, true)), e: toBase64(new Uint8Array(e.buffer)) };
}

const bitsApart = (a, b) => {
  const x = fromBase64(a), y = fromBase64(b);
  let n = 0;
  for (let i = 0; i < x.length; i++) for (let v = x[i] ^ y[i]; v; v &= v - 1) n++;
  return n;
};

/** How alike two photos are: differing fingerprint bits (best mirror direction) and cosine similarity. */
export function compare(a, b) {
  const u = new Int8Array(fromBase64(a.e).buffer), v = new Int8Array(fromBase64(b.e).buffer);
  let uv = 0, uu = 0, vv = 0;
  for (let i = 0; i < u.length; i++) { uv += u[i] * v[i]; uu += u[i] * u[i]; vv += v[i] * v[i]; }
  return { bits: Math.min(bitsApart(a.f, b.f), bitsApart(a.m, b.f)), cosine: uv / Math.sqrt(uu * vv || 1) };
}
