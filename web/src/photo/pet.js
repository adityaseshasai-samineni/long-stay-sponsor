// Does a photo show a dog or cat? The photo network's own ImageNet classifier, shrunk
// (ml/listing_checks.py; test results in reports/listing_checks.json).
const int8 = (s) => new Int8Array(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);

export const loadPetCheck = (json) => ({ ...json, R: int8(json.R), L: int8(json.L), pet: new Set(json.pet) });

/** Chance (0-1) that the photo behind this embedding shows a dog or a house cat. */
export function petChance({ R, L, scale, bias, rank, pet }, embedding) {
  const n = embedding.length, z = Float64Array.from(bias);
  for (let r = 0; r < rank; r++) {
    let v = 0;
    for (let i = 0; i < n; i++) v += R[r * n + i] * embedding[i];
    v *= scale[r];
    for (let k = 0; k < z.length; k++) z[k] += L[r * z.length + k] * v;
  }
  const top = z.reduce((a, b) => Math.max(a, b), -Infinity);
  let all = 0, pets = 0;
  z.forEach((x, k) => { const p = Math.exp(x - top); all += p; if (pet.has(k)) pets += p; });
  return pets / all;
}
