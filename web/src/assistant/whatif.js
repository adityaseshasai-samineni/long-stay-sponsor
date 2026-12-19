// "What could help": changes to the listing that were associated with shorter waits
// *for listings from the same rescuer* (ml/whatif_effects.py: rescuer fixed effects,
// pet controls, 95% ranges). Only changes whose whole range points the right way are
// shown. This replaced re-running the stay model on edited listings, which mixed the
// effect of, say, photos with everything else that differs between rescuers.

import { t } from "../i18n/index.js";

const binOf = (x, bins) => bins.find(([lo, hi]) => x > lo && x <= hi)?.[2];

const BINARY = [
  // [effect key, listing already has it?, what to tell the rescuer]
  ["has video", (l) => l.VideoAmt > 0, "help.video"],
  ["has name", (l) => l.Name.trim().length > 0, "help.name"],
  ["free adoption", (l) => l.Fee === 0, "help.free"],
  ["vaccinated", (l) => l.Vaccinated === 1, "help.vaccinate"],
  ["dewormed", (l) => l.Dewormed === 1, "help.deworm"],
  ["sterilised", (l) => l.Sterilized === 1, "help.sterilise"],
];

/** Returns [{ text, pp, lo, hi }] sorted by effect; pp < 0 = fewer pets still waiting. */
export function listingHelps(l, effects, words) {
  if (!effects) return [];
  const out = [];
  const step = (contrasts, bins, x, label) => {
    // The nearest step up whose whole 95% range shows fewer pets waiting: the smallest
    // change the evidence supports (not the biggest, which would overstate it).
    const cur = binOf(x, bins);
    const order = bins.map(([, , b]) => b);
    let best = null;
    for (const b of order.slice(order.indexOf(cur) + 1)) {
      const c = contrasts[`${cur}->${b}`];
      if (c && c.hi < 0) { best = { ...c, to: b }; break; }
    }
    if (best) out.push({ text: label(best.to), pp: best.pp, lo: best.lo, hi: best.hi });
  };
  step(effects.photo_contrasts, effects.photo_bins, l.PhotoAmt,
    (b) => (l.PhotoAmt === 0 ? t("help.addPhoto") : t("help.addPhotos", { bin: b })));
  step(effects.word_contrasts, effects.word_bins, words,
    (b) => t("help.longerDesc", { bin: b }));
  for (const [key, has, text] of BINARY) {
    const e = effects.within_rescuer[key];
    if (e && !has(l) && e.hi < 0) out.push({ text: t(text), pp: e.pp, lo: e.lo, hi: e.hi });
  }
  return out.sort((a, b) => a.pp - b.pp);
}
