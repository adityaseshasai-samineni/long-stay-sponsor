// Browser port of ml/text_model.py: scikit-learn TfidfVectorizer (word 1-2 grams with
// strip_accents="unicode", and char_wb 2-4 grams) followed by ridge regression.
// web/scripts/parity.mjs checks it against Python on all training descriptions.
import { COMBINING_RANGES } from "./pyCombining.js";
import { PY_WHITESPACE } from "./features.js";

function isCombining(cp) {
  let lo = 0, hi = COMBINING_RANGES.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const [a, b] = COMBINING_RANGES[mid];
    if (cp < a) hi = mid - 1;
    else if (cp > b) lo = mid + 1;
    else return true;
  }
  return false;
}

// sklearn strip_accents_unicode: unchanged if ASCII, else NFKD minus combining characters.
export function stripAccents(s) {
  if (/^[\x00-\x7f]*$/.test(s)) return s;
  let out = "";
  for (const ch of s.normalize("NFKD")) if (!isCombining(ch.codePointAt(0))) out += ch;
  return out;
}

// Python's (?u)\b\w\w+\b == maximal runs of 2+ "word" characters, where Python's \w is
// str.isalnum() or "_" (letters and numbers; NOT combining marks).
const WORD_RUN = /[\p{L}\p{N}_]{2,}/gu;

function wordNgrams(doc) {
  const tokens = doc.match(WORD_RUN) ?? [];
  const out = tokens.slice();
  for (let i = 0; i + 1 < tokens.length; i++) out.push(tokens[i] + " " + tokens[i + 1]);
  return out;
}

function charWbNgrams(doc, minN, maxN) {
  const out = [];
  for (const word of doc.split(PY_WHITESPACE)) {
    if (!word) continue;
    const w = [" ", ...word, " "]; // code points, like Python string indexing
    for (let n = minN; n <= maxN; n++) {
      let offset = 0;
      out.push(w.slice(0, n).join(""));
      while (offset + n < w.length) {
        offset++;
        out.push(w.slice(offset, offset + n).join(""));
      }
      if (offset === 0) break; // short word counted once
    }
  }
  return out;
}

/** Prepare the exported model once: term -> column lookup per vectorizer. */
export function loadTextModel(json) {
  return {
    ...json,
    vectorizers: json.vectorizers.map((v) => ({ ...v, index: new Map(v.terms.map((t, i) => [t, i])) })),
  };
}

/** Returns [txt_ev, txt_long] for one description (null/undefined = empty). */
export function textScores(description, model) {
  const raw = description ?? "";
  const scores = model.intercept.slice();
  for (const v of model.vectorizers) {
    let doc = v.lowercase ? raw.toLowerCase() : raw;
    if (v.strip_accents === "unicode") doc = stripAccents(doc);
    const grams = v.analyzer === "char_wb" ? charWbNgrams(doc, v.ngram_range[0], v.ngram_range[1])
      : wordNgrams(doc);
    const counts = new Map();
    for (const g of grams) {
      const col = v.index.get(g);
      if (col !== undefined) counts.set(col, (counts.get(col) ?? 0) + 1);
    }
    let norm = 0;
    const vals = [];
    for (const [col, c] of counts) {
      const val = (v.sublinear_tf ? 1 + Math.log(c) : c) * v.idf[col];
      vals.push([col, val]);
      norm += val * val;
    }
    norm = Math.sqrt(norm);
    if (norm === 0) continue;
    for (const [col, val] of vals) {
      for (let k = 0; k < scores.length; k++) scores[k] += v.weights[k][col] * (val / norm);
    }
  }
  return scores;
}
