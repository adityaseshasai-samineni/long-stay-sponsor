// Names that come from the data (states, breeds) shown in the interface language.
// Breed names stay in English everywhere, as on PetFinder.my. State names use the
// data's names (which are also the Malay names) unless the language has its own.
import { DICTS, locale, t } from "./index.js";
import { NO_NAME } from "../stay/features.js";

export const stateName = (s) => DICTS[locale()][`state.${s.id}`] ?? s.name;

export function breedName(labels, l) {
  const all = [...labels.breeds["1"], ...labels.breeds["2"]];
  const b1 = all.find((b) => b.id === l.Breed1)?.name;
  const b2 = l.Breed2 && l.Breed2 !== l.Breed1 ? all.find((b) => b.id === l.Breed2)?.name : null;
  return b2 ? `${b1} × ${b2}` : b1;
}

/** The typed name, or "" when it is empty or a placeholder such as "No Name Yet" (same test as the model's has_name). */
const named = (l) => { const s = l.Name?.trim() ?? ""; return NO_NAME.test(s.toLowerCase()) ? "" : s; };
const group = (l) => t("pets.count", { n: l.Quantity, dog: l.Type === 1, young: l.Age < 12 });

/** A listing's display name. Several pets with no name are named by count ("5 puppies, no names yet"). */
export function listingName(l) {
  const typed = named(l);
  if (typed) return typed;
  return l.Quantity > 1 ? t("card.noNames", { group: group(l) }) : t("card.unnamed");
}

/** The name inside a sentence: "Milo", "3 kittens", "this dog" (no "no names yet" mid-sentence). */
export function nameInSentence(l) {
  return named(l) || (l.Quantity > 1 ? group(l) : t("name.this", { dog: l.Type === 1 }));
}
export const capitalise = (s) => s.charAt(0).toLocaleUpperCase(locale()) + s.slice(1);

/** The species part of the subtitle. For several pets it carries the count, unless the name already does. */
export function speciesLabel(l) {
  if (!(l.Quantity > 1)) return t(`species.${l.Type}`);
  return named(l) ? group(l) : null;
}
