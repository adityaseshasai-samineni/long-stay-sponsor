// Donor app: a need-ranked feed of pets, a pet page with the itemised cost of care,
// a sandbox checkout and a per-pet sponsor list. The catalog's predictions are computed
// ahead of time by the same browser code (scripts/precompute_catalog.mjs), so this page
// doesn't download the ONNX runtime or the models. A pet without stored predictions
// (e.g. one published from the assistant) loads the models on demand.
import "../styles.css";
import "./donor.css";
import { fundingGoal } from "../stay/costModel.js";
import { survival } from "../stay/careDays.js";
import { LOCALES, locale, onLocaleChange, setLocale, setTitleKey, t, translateStatic } from "../i18n/index.js";
import { monthlyPlan } from "../stay/monthlyPlan.js";
import { published } from "../published.js";
import { reviews, reviewState } from "../safeguards/review.js";
import { clock, daysSince, giftsFor, petState, unread, views } from "./store.js";
import { renderFeed, renderHow, renderPet, renderReview, renderSponsoring, renderMessage } from "./views.js";
import { el } from "./dom.js";

const view = document.getElementById("view");
const langBox = document.getElementById("lang");
const ctx = { stay: null, demo: [], catalog: [], pets: [], byId: new Map() };
const MONTH = 30;
const ROTATION = 150; // impressions after which a pet's place halves (week 4 "need, rotating")

setTitleKey("donor.title");

const json = (p) => fetch(import.meta.env.BASE_URL + p).then((r) => {
  if (!r.ok) throw new Error(`${p}: HTTP ${r.status}`);
  return r.json();
});

function buildLanguageSwitcher() {
  langBox.replaceChildren(
    el("span", { class: "lang-label", id: "lang-label" }, t("lang.label")),
    el("div", { class: "seg-options", role: "radiogroup", "aria-labelledby": "lang-label" },
      LOCALES.map((L) => el("label", { class: "seg", lang: L.html },
        el("input", { type: "radio", name: "ui-lang", value: L.code, checked: L.code === locale(),
          onchange: () => setLocale(L.code) }),
        el("span", {}, L.name)))));
}

// A vet item paid for in the demo no longer counts toward the goal. The wait prediction is
// left alone: within the same rescuer, vaccination and deworming show no effect on the wait.
const DONE = { vaccination: { Vaccinated: 1 }, deworming: { Dewormed: 1 }, sterilisation: { Sterilized: 1 }, injury_treatment: { Health: 1 } };

const DAYS_PER_MONTH = 30.4;
const hidden = (review) => review === "held" || review === "removed";

/** Goal, monthly plan, funding and feed score for every pet (cheap: predictions are computed once). */
export function enrich() {
  const queue = reviews();
  ctx.pets = ctx.catalog.map((raw, i) => {
    const pred = ctx.preds[i], need = ctx.needs[i];
    const st = petState(raw.PetID);
    const adopted = st?.adopted != null;
    // Only pets this donor follows move with the demo clock; the rest stay as they are today.
    const aged = st ? Math.max((adopted ? st.adopted : clock()) - st.since, 0) : 0;
    const review = reviewState(raw.PetID, queue); // null, reported, held or removed
    const p = Object.assign({ ...raw }, st?.verified ? { verified: true } : {}, ...(st?.done ?? []).map((k) => DONE[k]));
    const waited = p.demo.listed_days_ago + aged;
    const goal = fundingGoal(p, pred.proba, { horizon: MONTH, waited }, ctx.stay.cost);
    const plan = monthlyPlan(p, pred.proba, waited, ctx.stay.cost);
    const mine = giftsFor(p.PetID);
    const ledger = p.demo.ledger.map((g) => ({ ...g, days_ago: g.days_ago + aged }));
    const raised = (st?.pot ?? 0) + ledger.filter((g) => g.days_ago < MONTH).reduce((a, g) => a + g.amount, 0)
      + mine.filter((g) => daysSince(g.at) < MONTH).reduce((a, g) => a + g.amount, 0);
    const share = Math.min(raised / Math.max(goal.goal, 1), 1);
    // Need now = P(still waiting at day 100 | waited so far), on the standard presentation.
    const needNow = Math.min(need.proba[4] / Math.max(survival(need.proba, waited), 1e-9), 1);
    const seen = p.demo.impressions + views(p.PetID);
    const score = share >= 1 || adopted || hidden(review) ? -1 : needNow * (1 - share) / (1 + seen / ROTATION);
    // The model and the costs use the age when the pet was listed; people see today's age.
    const Age = raw.Age + Math.floor(waited / DAYS_PER_MONTH);
    return { ...p, Age, pred, need, goal, plan, waited, ledger, raised, share, needNow, score, mine: p.mine ?? false, gifts: mine, adopted, review, hidden: adopted || hidden(review) };
  });
  ctx.byId = new Map(ctx.pets.map((p) => [p.PetID, p]));
}

/** Listings published from the assistant on this device join the catalog. */
function setCatalog() {
  ctx.catalog = [...ctx.demo, ...published(ctx.modelVersion)];
  ctx.preds = ctx.catalog.map((p) => p.pred);
  ctx.needs = ctx.catalog.map((p) => p.need);
}

function badge() {
  const a = document.querySelector('.tabbar a[data-tab="sponsoring"]'), n = unread();
  a.querySelector(".badge")?.remove();
  if (n) a.append(el("span", { class: "badge" }, String(n), el("span", { class: "visually-hidden" }, ` ${t("upd.unread", { n })}`)));
}

function route() {
  const hash = location.hash || "#/";
  for (const a of document.querySelectorAll(".tabbar a")) {
    const on = (a.dataset.tab === "pets" && (hash === "#/" || hash.startsWith("#/pet/")))
      || (a.dataset.tab === "sponsoring" && hash.startsWith("#/sponsoring"));
    if (on) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  }
  if (!ctx.stay) return;
  enrich();
  const actions = { onChange: route, refresh: enrich, reload: () => { setCatalog(); route(); } };
  const m = hash.match(/^#\/pet\/([\w-]+)/);
  if (m) renderPet(view, ctx, m[1], actions);
  else if (hash.startsWith("#/sponsoring")) renderSponsoring(view, ctx, actions);
  else if (hash.startsWith("#/how")) renderHow(view);
  else if (hash.startsWith("#/review")) renderReview(view, ctx, actions);
  else renderFeed(view, ctx, actions);
  badge();
}

window.addEventListener("hashchange", () => { route(); window.scrollTo(0, 0); view.focus({ preventScroll: true }); });
onLocaleChange((code) => {
  translateStatic();
  buildLanguageSwitcher();
  langBox.querySelector(`input[value="${code}"]`)?.focus();
  route();
});

(async () => {
  translateStatic();
  buildLanguageSwitcher();
  route();
  renderMessage(view, t("feed.loading"));
  try {
    const [cost, labels, data, fees] = await Promise.all(
      ["models/cost_config.json", "data/labels.json", "data/demo_pets.json", "models/fees.json"].map(json));
    ctx.demo = data.pets;
    ctx.modelVersion = data.predictions.model_version;
    setCatalog();
    const missing = ctx.catalog.map((p, i) => (p.pred && p.need ? -1 : i)).filter((i) => i >= 0);
    if (missing.length) {
      const models = await import("../models.js"); // ONNX only when a pet has no stored predictions
      const stay = await models.loadStay();
      const list = missing.map((i) => ctx.catalog[i]);
      const [preds, needs] = [await models.predict(stay, list), await models.needForAll(stay, list)];
      missing.forEach((i, k) => { ctx.preds[i] = preds[k]; ctx.needs[i] = needs[k]; });
    }
    ctx.stay = { cost, labels };
    ctx.fees = fees; // what a licensed Malaysian gateway charges (ml/funding_inputs.json)
  } catch (err) {
    console.error(err);
    renderMessage(view, t("load.error"), true);
    return;
  }
  route();
  window.__donor = ctx; // for tests and debugging
})();
