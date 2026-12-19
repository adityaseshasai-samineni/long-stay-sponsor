// Is a new listing a copy or a repost of one we have? Thresholds and test results:
// ml/duplicates.py and reports/duplicates.json. A match never rejects anything; it asks the
// same rescuer "is this the same pet?", or sends another rescuer's listing to a person.
import { compare } from "../photo/signature.js";
import { descriptionLength } from "../stay/features.js";

export const MAX_BITS = 40;     // of 256
export const MIN_COSINE = 0.9;
export const MIN_TEXT = 0.6;
const MIN_WORDS = 20;

/** The set of 5-character pieces of a text, ignoring case and punctuation. */
export function pieces(text) {
  const t = [...(text ?? "").toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim()];
  const out = new Set();
  for (let i = 0; i + 5 <= t.length; i++) out.add(t.slice(i, i + 5).join(""));
  return out;
}

export function textSimilarity(a, b) {
  let both = 0;
  for (const x of a) if (b.has(x)) both++;
  return both / Math.max(a.size + b.size - both, 1);
}

/**
 * @param {object} listing the new listing, with `signatures` of its photos and `rescuer`
 * @param {object[]} others earlier listings (signatures optional: demo pets have drawings)
 * @returns {{pet: object, kind: "photo"|"text", sameRescuer: boolean}|null} the strongest match;
 *   another rescuer's listing counts before the rescuer's own
 */
export function findCopy(listing, others) {
  const long = descriptionLength(listing) >= MIN_WORDS, mine = long ? pieces(listing.Description) : null;
  const found = [];
  for (const pet of others) {
    const sameRescuer = pet.rescuer === listing.rescuer;
    const photo = (listing.signatures ?? []).some((a) => (pet.signatures ?? []).some((b) => {
      const { bits, cosine } = compare(a, b);
      return bits <= MAX_BITS || cosine >= MIN_COSINE;
    }));
    // Rescuers reuse their own wording all the time, so text only counts between rescuers.
    if (photo) found.push({ pet, kind: "photo", sameRescuer });
    else if (!sameRescuer && long && textSimilarity(mine, pieces(pet.Description)) >= MIN_TEXT) found.push({ pet, kind: "text", sameRescuer });
  }
  return found.sort((a, b) => a.sameRescuer - b.sameRescuer)[0] ?? null;
}
