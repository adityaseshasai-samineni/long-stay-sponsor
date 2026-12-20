// Listing assistant: a rescuer fills in a listing; the kennel card shows the predicted
// wait, the cost of care while waiting, and what could help, all computed in the browser.
// Available in English, Bahasa Melayu, 中文 and தமிழ் (src/i18n).
import "./styles.css";
import { SECTIONS, emptyListing } from "./assistant/schema.js";
import { goalFor, lengthOf, loadPhoto, loadStay, needFor, predict, scorePhoto } from "./models.js";
import { renderCard, renderChooseSpecies, waitSummary, rm } from "./assistant/card.js";
import { listingHelps } from "./assistant/whatif.js";
import { createSheet } from "./ui/sheet.js";
import { LOCALES, locale, onLocaleChange, setLocale, t, translateStatic } from "./i18n/index.js";
import { stateName } from "./i18n/names.js";
import { isPublished, publish, published, thumbnail } from "./published.js";
import { nameInSentence } from "./i18n/names.js";
import { findCopy } from "./safeguards/copies.js";
import { REVIEW_GOAL } from "./safeguards/limits.js";
import { addReview, forget, reviewState } from "./safeguards/review.js";
import { readable, vocabulary } from "./safeguards/words.js";

const form = document.getElementById("listing");
const card = document.getElementById("card");
const toggle = document.querySelector(".card-toggle");
const langBox = document.getElementById("lang");
const state = { listing: emptyListing(), photos: [], stay: null, labels: null };

const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) e.setAttribute(k, v === true ? "" : v);
  }
  e.append(...kids.flat().filter((k) => k != null && k !== false));
  return e;
};

// ------------------------------------------------------------------ language switcher
function buildLanguageSwitcher() {
  langBox.replaceChildren(
    el("span", { class: "lang-label", id: "lang-label" }, t("lang.label")),
    el("div", { class: "seg-options", role: "radiogroup", "aria-labelledby": "lang-label" },
      LOCALES.map((L) => el("label", { class: "seg", lang: L.html },
        el("input", { type: "radio", name: "ui-lang", value: L.code, checked: L.code === locale(),
          onchange: () => setLocale(L.code) }),
        el("span", {}, L.name)))));
}

onLocaleChange((code) => {
  translateStatic();
  buildLanguageSwitcher();
  langBox.querySelector(`input[value="${code}"]`)?.focus(); // keep keyboard focus on the switcher
  if (!state.stay) return;
  buildForm();
  renderPhotos();
  schedule();
});

// ------------------------------------------------------------------ form fields
let uid = 0;
function field(f) {
  const id = `f-${f.key}-${uid++}`;
  const l = state.listing;
  const hintText = f.hint ? t(f.hint) : "";
  const hint = hintText ? el("p", { class: "hint", id: id + "-hint" }, hintText) : null;
  const described = hintText ? id + "-hint" : null;
  switch (f.type) {
    case "segmented":
      return el("fieldset", { class: "field segmented", "data-key": f.key },
        el("legend", {}, t(f.label)),
        el("div", { class: "seg-options" }, f.options.map(([v, key]) =>
          el("label", { class: "seg" },
            el("input", { type: "radio", name: f.key, value: v, checked: l[f.key] === v,
              onchange: () => update({ [f.key]: v }) }),
            el("span", {}, t(key))))),
        hint);
    case "text":
      return el("div", { class: "field", "data-key": f.key }, el("label", { for: id }, t(f.label)),
        el("input", { id, type: "text", value: l[f.key], placeholder: t(f.placeholder), "aria-describedby": described,
          oninput: (e) => update({ [f.key]: e.target.value }) }), hint);
    case "textarea": {
      const counter = el("p", { class: "hint counter", id: id + "-count" }, t("count.words", { n: lengthOf(l) }));
      return el("div", { class: "field wide", "data-key": f.key }, el("label", { for: id }, t(f.label)),
        el("textarea", { id, rows: 7, placeholder: t(f.placeholder), "aria-describedby": `${id}-count ${id}-hint`,
          oninput: (e) => {
            update({ [f.key]: e.target.value });
            counter.textContent = t("count.words", { n: lengthOf(state.listing) });
          } },
        l[f.key]), counter, hint);
    }
    case "number":
    case "age": {
      const out = f.type === "age" ? el("span", { class: "age-words" }, t("age.words", { m: l.Age })) : null;
      return el("div", { class: "field", "data-key": f.key }, el("label", { for: id }, t(f.label)),
        el("div", { class: "num-row" },
          el("input", { id, type: "number", inputmode: "numeric", min: f.min ?? 0, max: f.max ?? 255, step: f.step ?? 1,
            value: l[f.key], "aria-describedby": described,
            oninput: (e) => {
              const v = Math.max(Number(e.target.value) || 0, f.min ?? 0);
              if (out) out.textContent = t("age.words", { m: v });
              update({ [f.key]: v });
            } }), out), hint);
    }
    case "breed":
      return el("div", { class: "field", "data-key": f.key }, el("label", { for: id }, t(f.label)),
        breedSelect(id, f), hint);
    case "colors":
      return el("fieldset", { class: "field colors", "data-key": f.key }, el("legend", {}, t(f.label)),
        el("div", { class: "color-row" }, [1, 2, 3].map((k) =>
          el("select", { "aria-label": k === 1 ? t("color.main") : t("color.n", { n: k }),
            onchange: (e) => update({ ["Color" + k]: Number(e.target.value) }) },
          k > 1 ? el("option", { value: 0, selected: l["Color" + k] === 0 }, t("color.none")) : null,
          state.labels.colors.map((c) => el("option", { value: c.id, selected: l["Color" + k] === c.id }, t(`color.${c.id}`)))))),
        hint);
    case "state":
      return el("div", { class: "field", "data-key": f.key }, el("label", { for: id }, t(f.label)),
        el("select", { id, onchange: (e) => update({ State: Number(e.target.value) }) },
          [...state.labels.states]
            .sort((a, b) => stateName(a).localeCompare(stateName(b), locale()))
            .map((s) => el("option", { value: s.id, selected: l.State === s.id }, stateName(s)))));
    case "photos":
      return photoField(id);
    default:
      throw new Error(f.type);
  }
}

function breedSelect(id, f) {
  const l = state.listing;
  if (l.Type == null) {
    return el("select", { id, "data-breed": f.key, disabled: true },
      el("option", {}, f.optional ? t("breed.none") : t("breed.chooseSpecies")));
  }
  const breeds = state.labels.breeds[String(l.Type)];
  const common = breeds.filter((b) => b.n >= 50);
  const az = [...breeds].sort((a, b) => a.name.localeCompare(b.name));
  return el("select", { id, "data-breed": f.key, onchange: (e) => update({ [f.key]: Number(e.target.value) }) },
    f.optional ? el("option", { value: 0, selected: l[f.key] === 0 }, t("breed.none")) : null,
    el("optgroup", { label: t("breed.common") }, common.map((b) => el("option", { value: b.id, selected: l[f.key] === b.id }, b.name))),
    el("optgroup", { label: t("breed.all") }, az.map((b) => el("option", { value: b.id }, b.name))));
}

function photoField(id) {
  const list = el("ul", { class: "photo-list", "aria-live": "polite" });
  const input = el("input", { id, type: "file", accept: "image/*", multiple: true, class: "visually-hidden",
    onchange: (e) => addPhotos([...e.target.files]).then(() => { e.target.value = ""; }) });
  state.photoList = list;
  state.photoNote = el("p", { class: "note photo-effect", hidden: true });
  return el("div", { class: "field wide", "data-key": "photos" },
    el("label", { for: id, class: "photo-drop" },
      el("strong", {}, t("photos.add")),
      el("span", {}, t("photos.addHint"))),
    input, list, state.photoNote);
}

function buildForm() {
  form.replaceChildren(...SECTIONS.map((s) =>
    el("section", { class: "form-section", "aria-labelledby": "h-" + s.title.replace(".", "-") },
      el("h2", { id: "h-" + s.title.replace(".", "-") }, t(s.title)),
      el("div", { class: "fields" }, s.fields.map(field)))));
}

// ------------------------------------------------------------------ photos
async function addPhotos(files) {
  const photo = loadPhoto();
  for (const file of files) {
    const item = { file, url: URL.createObjectURL(file), status: "checking" };
    state.photos.push(item);
    renderPhotos();
    try {
      Object.assign(item, await scorePhoto(await photo, file), { status: "done" });
    } catch (err) {
      console.error(err);
      item.status = "error";
    }
    renderPhotos();
  }
  update({ PhotoAmt: state.photos.length });
}

function bestPhoto() {
  const done = state.photos.filter((p) => p.status === "done" && p.hasPet);
  return done.length ? done.reduce((a, b) => (b.appeal > a.appeal ? b : a)) : null;
}

/** What the evidence supports about cover appeal (within the same rescuer), next to the photos. */
function renderPhotoNote(best) {
  const a = state.stay?.effects?.appeal_within;
  if (!state.photoNote) return;
  state.photoNote.hidden = !(best && a);
  if (best && a) {
    state.photoNote.textContent = t("photo.effectNote", { points: Math.round(a.per_points),
      pp: Math.abs(a.pp).toFixed(0), lo: Math.abs(a.hi).toFixed(0), hi: Math.abs(a.lo).toFixed(0) });
  }
}

function renderPhotos() {
  if (!state.photoList) return;
  const best = bestPhoto();
  renderPhotoNote(best);
  state.photoList.replaceChildren(...state.photos.map((p, i) => {
    const isCover = i === 0;
    const note = p.status === "checking" ? t("photo.checking")
      : p.status === "error" ? t("photo.error")
      : p.hasPet ? t("photo.appeal", { score: Math.round(p.appeal) }) : t("photo.nopet");
    return el("li", { class: "photo" + (p === best && state.photos.length > 1 ? " best" : "") },
      el("img", { src: p.url, alt: t("photo.alt", { n: i + 1 }) }),
      el("div", { class: "photo-meta" },
        el("p", { class: "photo-score" }, note),
        isCover ? el("p", { class: "photo-tag" }, t("photo.cover")) : null,
        p === best && state.photos.length > 1 && !isCover
          ? el("button", { type: "button", class: "link", onclick: () => makeCover(p) }, t("photo.useCover")) : null,
        (p.hasPet ? p.tips ?? [] : []).map((tip) => el("p", { class: "photo-tip" }, t(`tip.${tip.stat}`))),
        el("button", { type: "button", class: "link quiet", onclick: () => removePhoto(p) }, t("photo.remove"))));
  }));
}

function makeCover(p) {
  state.photos = [p, ...state.photos.filter((q) => q !== p)];
  renderPhotos();
  schedule();
}
// Forgiveness instead of a confirm dialog: removing is instant and can be undone.
let undoTimer = 0;
function removePhoto(p) {
  const at = state.photos.indexOf(p);
  state.photos = state.photos.filter((q) => q !== p);
  renderPhotos();
  update({ PhotoAmt: state.photos.length });
  clearTimeout(undoTimer);
  state.undo?.forget();
  const bar = el("p", { class: "undo", role: "status" }, t("photo.removed", { n: at + 1 }) + " ",
    el("button", { type: "button", class: "link", onclick: () => {
      clearTimeout(undoTimer);
      state.photos.splice(Math.min(at, state.photos.length), 0, p);
      bar.remove();
      state.undo = null;
      renderPhotos();
      update({ PhotoAmt: state.photos.length });
    } }, t("photo.undo")));
  state.photoList.after(bar);
  state.undo = { forget: () => { bar.remove(); URL.revokeObjectURL(p.url); } };
  undoTimer = setTimeout(() => { state.undo?.forget(); state.undo = null; }, 8000);
}

// ------------------------------------------------------------------ prediction
let pending = 0;
function update(patch) {
  const typeChanged = "Type" in patch && patch.Type !== state.listing.Type;
  Object.assign(state.listing, patch);
  if (typeChanged) {
    // The most listed breed for the species (mixed breed for dogs, domestic short hair for cats).
    const first = state.labels.breeds[String(state.listing.Type)][0].id;
    Object.assign(state.listing, { Breed1: first, Breed2: 0 });
    for (const sel of form.querySelectorAll("select[data-breed]")) {
      const f = SECTIONS[0].fields.find((x) => x.key === sel.dataset.breed);
      sel.replaceWith(breedSelect(sel.id, f));
    }
  }
  schedule();
}

// No artificial delay: coalesce edits into at most one prediction per frame, and if
// one is still running, run once more when it finishes.
let busy = false, dirty = false;
function schedule() {
  if (pending) return;
  pending = requestAnimationFrame(async () => {
    pending = 0;
    if (busy) { dirty = true; return; }
    busy = true;
    try { await render(); } finally { busy = false; }
    if (dirty) { dirty = false; schedule(); }
  });
}

// ------------------------------------------------------------------ publish to the donor feed
// Before a listing goes live it is compared with earlier ones (safeguards/copies.js).
//   the same rescuer's photo   -> ask: same pet (update, the wait carries on) or another pet?
//   another rescuer's photo or text, no dog or cat in any photo, text that isn't words,
//   or an unusually high cost -> a person looks first
const live = { id: null, snapshot: null, status: null, match: null, reason: null, asOther: false };
const demoPets = () => (demoPets.list ??= fetch(import.meta.env.BASE_URL + "data/demo_pets.json").then((r) => r.json()).then((d) => d.pets));
// Listings that are held or removed don't count: a copier's listing must not block the pet's real rescuer.
const earlier = async () => [...published().filter((p) => !["held", "removed"].includes(reviewState(p.PetID))), ...(await demoPets().catch(() => [])).map((p) => ({ ...p, rescuer: p.PetID }))];

function publishState(snapshot, data) {
  const on = live.id && isPublished(live.id), review = on ? reviewState(live.id) : null;
  let status = live.status ?? "new";
  if (!["checking", "repost", "failed"].includes(status)) {
    status = !on || review === "removed" ? "new" : review === "held" ? "held" : live.snapshot === snapshot ? "live" : "changed";
  }
  if (state.photos.some((p) => p.status === "checking")) status = "checking"; // wait for the photo checks
  if (status === "repost" && live.snapshot !== snapshot) status = live.status = "new"; // edited since we asked
  const run = (opts) => () => publishListing(data, snapshot, opts);
  return {
    status, href: `${import.meta.env.BASE_URL}#/${status === "held" ? "review" : `pet/${live.id}`}`,
    name: live.match ? nameInSentence(live.match.pet) : "", reason: live.match?.kind ?? live.reason ?? "goal", max: rm(REVIEW_GOAL), edited: live.snapshot !== snapshot,
    canActAsOther: published().length > 0, asOther: live.asOther,
    verified: published().find((p) => p.PetID === live.id)?.verified ?? false,
    on: { publish: run({}), samePet: run({ replace: live.match?.pet.PetID }), otherPet: run({ newPet: true }),
      asOther: (v) => { live.asOther = v; live.status = null; live.id = null; schedule(); } },
  };
}

async function publishListing({ l, pred, need, goal, cover, photos }, snapshot, { replace = null, newPet = false }) {
  Object.assign(live, { status: "checking", snapshot });
  schedule();
  try {
    const rescuer = live.asOther ? "other" : "me";
    const listing = { ...l, rescuer, signatures: photos.map((p) => p.signature) };
    const id = replace ?? live.id;
    const match = findCopy(listing, (await earlier()).filter((p) => p.PetID !== id));
    if (match?.sameRescuer && !newPet && !replace) {
      Object.assign(live, { status: "repost", match });
    } else {
      const copied = match && !match.sameRescuer ? match : null;
      state.vocab ??= vocabulary(state.stay.text);
      const reason = !photos.some((p) => p.hasPet) ? "nopet" : !readable(l.Description, state.vocab) ? "words" : goal > REVIEW_GOAL ? "goal" : null;
      live.id = publish({ id, listing: l, pred, need, rescuer, signatures: listing.signatures, model: state.stay.meta.version,
        cover: cover ? await thumbnail(cover.file) : null });
      forget(live.id); // a new version is checked afresh
      if (copied) addReview({ petId: live.id, kind: copied.kind, otherId: copied.pet.PetID });
      else if (reason) addReview({ petId: live.id, kind: reason });
      Object.assign(live, { status: null, match: copied, reason });
    }
  } catch (err) {
    console.error(err);
    live.status = "failed";
  }
  schedule();
  // The card is rebuilt, so put keyboard focus on what replaced the button.
  requestAnimationFrame(() => setTimeout(() => card.querySelector(".publish a, .publish button")?.focus({ preventScroll: true }), 150));
}

async function render() {
  const { stay } = state;
  const cover = state.photos[0]?.status === "done" ? state.photos[0] : null;
  // The stay model uses the cover photo's predicted appeal (missing until it is scored, or if it shows no pet).
  const l = { ...state.listing, appeal: cover?.hasPet ? cover.appeal : null };
  if (l.Type == null) {
    renderChooseSpecies(card);
    toggle.querySelector(".card-toggle-wait").textContent = t("bar.choose");
    toggle.querySelector(".card-toggle-goal").textContent = "";
    delete toggle.dataset.band;
    return;
  }
  const [pred] = await predict(stay, [l]);
  const need = await needFor(stay, l); // one session: run sequentially
  const goal30 = goalFor(stay, l, pred.proba, 30);
  const goal90 = goalFor(stay, l, pred.proba, 90);
  const snapshot = JSON.stringify([l, cover?.url]);
  const helps = listingHelps(l, stay.effects, lengthOf(l));
  const best = bestPhoto();
  renderCard(card, {
    listing: l, labels: state.labels, pred, need, goal30, goal90, helps,
    publish: publishState(snapshot, { l, pred, need, goal: goal30.goal, cover, photos: state.photos.filter((p) => p.signature) }),
    cover, best: best && best !== cover && (!cover || cover.hasPet) && best.appeal - (cover?.appeal ?? 0) >= 5 ? best : null,
  });
  const w = waitSummary(pred);
  toggle.querySelector(".card-toggle-wait").textContent = w.bar; // compact wording for the bar
  toggle.querySelector(".card-toggle-goal").textContent = t("bar.goal", { amount: rm(goal30.goal) });
  toggle.dataset.band = w.band;
}

const sheet = createSheet({
  sheet: document.querySelector(".sheet"), handle: toggle, scrim: document.querySelector(".sheet-scrim"),
});

// ------------------------------------------------------------------ start
(async () => {
  translateStatic();
  buildLanguageSwitcher();
  card.replaceChildren(el("p", { class: "loading" }, t("load.models")));
  try {
    state.stay = await loadStay();
  } catch (err) {
    console.error(err);
    card.replaceChildren(el("p", { class: "error" }, t("load.error")));
    return;
  }
  state.labels = state.stay.labels;
  buildForm();
  await render();
  sheet.measure();
  window.__assistant = state; // for tests and debugging
})();
