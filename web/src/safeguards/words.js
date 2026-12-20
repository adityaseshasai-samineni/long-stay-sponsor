// Does the description read like one? The share of its words that the description model knows
// (twin of ml/listing_checks.py). Only words in the letters a-z count, so Chinese and Tamil
// descriptions are not checked. Nothing is rejected: below MIN_KNOWN a person looks.
import { stripAccents } from "../stay/textScores.js";

export const MIN_KNOWN = 0.5;
const MIN_WORDS = 8;

/** Every word the model has seen, from its list of words and word pairs. */
export const vocabulary = (textModel) => new Set(textModel.vectorizers[0].terms.flatMap((t) => t.split(" ")));

/** Share of known words, or null when there are too few words to tell. */
export function knownShare(text, vocab) {
  const words = stripAccents((text ?? "").toLowerCase()).match(/(?<![\p{L}\p{N}])[a-z]{2,}(?![\p{L}\p{N}])/gu) ?? [];
  return words.length < MIN_WORDS ? null : words.filter((w) => vocab.has(w)).length / words.length;
}
export const readable = (text, vocab) => (knownShare(text, vocab) ?? 1) >= MIN_KNOWN;
