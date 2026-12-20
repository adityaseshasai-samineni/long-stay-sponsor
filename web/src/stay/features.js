// Browser port of ml/features.py (tabular_frame + calibration_segments).
// It must match Python exactly: web/scripts/parity.mjs checks it on all 14,993 training rows.

export const MIXED_BREED_ID = 307;

// Python's str.isspace() set (used by str.split()). JS's \s differs: it includes
// U+FEFF and excludes U+001C-U+001F and U+0085.
export const PY_WHITESPACE = /[\t\n\x0b\x0c\r\x1c-\x1f \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+/u;
export const NO_NAME = /^\s*$|no name|unnamed|not named|noname/u;

// pandas .str.len() counts code points; JS .length counts UTF-16 units (emoji = 2).
const codePoints = (s) => [...s].length;

const pyWordCount = (s) => s.split(PY_WHITESPACE).filter((w) => w.length > 0).length;

/**
 * @param {object} listing raw listing-form fields, same names as the Kaggle CSV
 *   (Type, Name, Age, Breed1, Breed2, Gender, Color1-3, MaturitySize, FurLength,
 *    Vaccinated, Dewormed, Sterilized, Health, Quantity, Fee, State, VideoAmt,
 *    PhotoAmt, Description), plus rescuer_listings (how many pets the rescuer has listed,
 *    this one included), which only the calibrator uses. State is the PetFinder state id, e.g. 41326.
 * @param {object} meta stay_model.meta.json (feature order + state index)
 * @param {number[]|null} text [txt_ev, txt_long] from textScores(), if the model uses text
 * @returns {Float32Array} features in meta.features order
 */
export function stayFeatures(listing, meta, text = null, override = null) {
  const name = listing.Name ?? "";
  const desc = listing.Description ?? "";
  const f = {
    ...listing,
    State: meta.state_index[String(listing.State)] ?? -1,
    is_mixed_breed: listing.Breed1 === MIXED_BREED_ID
      || (listing.Breed2 > 0 && listing.Breed2 !== listing.Breed1) ? 1 : 0,
    has_name: NO_NAME.test(name.toLowerCase()) ? 0 : 1,
    name_len: codePoints(name),
    desc_len: codePoints(desc),
    desc_words: pyWordCount(desc),
    n_colors: [listing.Color1, listing.Color2, listing.Color3].filter((c) => c > 0).length,
    is_free: listing.Fee === 0 ? 1 : 0,
    fee_per_pet: listing.Fee / Math.max(listing.Quantity, 1),
    txt_ev: text ? text[0] : undefined,
    txt_long: text ? text[1] : undefined,
    // Week 5: predicted appeal of the cover photo; missing (NaN) when there is no photo.
    appeal: listing.appeal == null ? NaN : listing.appeal,
    ...(override ?? {}), // e.g. the standard presentation for the need score
  };
  const out = new Float32Array(meta.features.length);
  const nullable = new Set(meta.nullable_features ?? []);
  meta.features.forEach((k, i) => {
    const v = f[k];
    if (typeof v !== "number" || (Number.isNaN(v) && !nullable.has(k))) throw new Error(`feature ${k} is not a number: ${v}`);
    out[i] = v;
  });
  return out;
}

/** 0/1 segment indicators used by the calibrator, in meta.calibrator.segments order. */
export function calibrationSegments(listing, meta, standardPresentation = false) {
  // rescuer_listings includes this one. Unknown history falls in the reference group (5-29 earlier).
  const earlier = listing.rescuer_listings == null ? NaN : listing.rescuer_listings - 1;
  const s = {
    seg_no_photo: !standardPresentation && listing.PhotoAmt === 0 ? 1 : 0,
    seg_age_0_2m: listing.Age <= 2 ? 1 : 0,
    seg_age_6_36m: listing.Age >= 6 && listing.Age <= 36 ? 1 : 0,
    seg_qty_4plus: listing.Quantity >= 4 ? 1 : 0,
    seg_cat: listing.Type === 2 ? 1 : 0,
    seg_first_listing: earlier === 0 ? 1 : 0,
    seg_earlier_1_4: earlier >= 1 && earlier <= 4 ? 1 : 0,
    seg_earlier_30plus: earlier >= 30 ? 1 : 0,
  };
  return meta.calibrator.segments.map((k) => s[k]);
}

/** Description word count exactly as the model sees it (Python str.split()). */
export const descriptionWords = (listing) => pyWordCount(listing.Description ?? "");

/**
 * Description length for the sponsor-feed bar and the word counter. Chinese has no spaces
 * between words, so Han characters count at about 1.5 characters per word; everything else
 * is counted like the model counts words. (The model's own desc_words feature is unchanged.)
 */
export function descriptionLength(listing) {
  const d = listing.Description ?? "";
  const han = (d.match(/\p{Script=Han}/gu) ?? []).length;
  return pyWordCount(d.replace(/\p{Script=Han}/gu, " ")) + Math.ceil(han / 1.5);
}
