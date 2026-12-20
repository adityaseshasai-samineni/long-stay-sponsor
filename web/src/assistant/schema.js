// Listing form fields. Codes follow the PetFinder.my dataset, so a filled-in form is
// exactly the `listing` object the stay model was trained on. Labels are i18n keys
// (src/i18n/en.js and the other languages).

export const YES_NO_UNSURE = [[1, "opt.yes"], [2, "opt.no"], [3, "opt.notSure"]];

export const SECTIONS = [
  {
    title: "sec.pet",
    fields: [
      // No default species: we never assume dog or cat (see reports/kyc_malaysia.md).
      { key: "Type", label: "f.Type", type: "segmented", options: [[1, "opt.dog"], [2, "opt.cat"]], value: null },
      { key: "Name", label: "f.Name", type: "text", value: "", placeholder: "ph.Name" },
      { key: "Age", label: "f.Age", type: "age", value: 3, hint: "hint.Age" },
      { key: "Gender", label: "f.Gender", type: "segmented", options: [[1, "opt.male"], [2, "opt.female"], [3, "opt.mixedGroup"]], value: 1 },
      { key: "Breed1", label: "f.Breed1", type: "breed", value: null, hint: "hint.breedEnglish" },
      { key: "Breed2", label: "f.Breed2", type: "breed", optional: true, value: 0 },
      { key: "colors", label: "f.colors", type: "colors", value: [1, 0, 0], hint: "hint.colors" },
      { key: "MaturitySize", label: "f.MaturitySize", type: "segmented", options: [[1, "opt.small"], [2, "opt.medium"], [3, "opt.large"], [4, "opt.xlarge"]], value: 2 },
      { key: "FurLength", label: "f.FurLength", type: "segmented", options: [[1, "opt.furShort"], [2, "opt.furMedium"], [3, "opt.furLong"]], value: 1 },
    ],
  },
  {
    title: "sec.health",
    fields: [
      { key: "Vaccinated", label: "f.Vaccinated", type: "segmented", options: YES_NO_UNSURE, value: 2 },
      { key: "Dewormed", label: "f.Dewormed", type: "segmented", options: YES_NO_UNSURE, value: 2 },
      { key: "Sterilized", label: "f.Sterilized", type: "segmented", options: YES_NO_UNSURE, value: 2 },
      { key: "Health", label: "f.Health", type: "segmented", options: [[1, "opt.healthy"], [2, "opt.minorInjury"], [3, "opt.seriousInjury"]], value: 1 },
    ],
  },
  {
    title: "sec.listing",
    fields: [
      { key: "carer", label: "f.carer", type: "segmented", options: [["individual", "opt.carerHome"], ["shelter", "opt.carerShelter"]], value: "individual", hint: "hint.carer" },
      // Values are listing counts with this one included; each stands for its group in calibrationSegments().
      { key: "rescuer_listings", label: "f.earlier", type: "segmented", options: [[1, "opt.earlier0"], [3, "opt.earlier1"], [15, "opt.earlier5"], [40, "opt.earlier30"]], value: 1, hint: "hint.earlier" },
      { key: "Quantity", label: "f.Quantity", type: "number", min: 1, max: 20, value: 1 },
      { key: "Fee", label: "f.Fee", type: "number", min: 0, max: 3000, step: 10, value: 0, hint: "hint.Fee" },
      { key: "State", label: "f.State", type: "state", value: 41326 },
      { key: "VideoAmt", label: "f.VideoAmt", type: "number", min: 0, max: 8, value: 0 },
    ],
  },
  {
    title: "sec.description",
    fields: [
      { key: "Description", label: "f.Description", type: "textarea", value: "", placeholder: "ph.Description",
        hint: "hint.descLanguage" },
    ],
  },
  {
    title: "sec.photos",
    fields: [{ key: "photos", label: "photos.add", type: "photos" }],
  },
];

/** A blank listing: species not chosen yet (the card asks for it first). */
export function emptyListing() {
  const l = { PhotoAmt: 0 };
  for (const s of SECTIONS) for (const f of s.fields) if ("value" in f) l[f.key] = f.value;
  [l.Color1, l.Color2, l.Color3] = l.colors;
  delete l.colors;
  return l;
}
