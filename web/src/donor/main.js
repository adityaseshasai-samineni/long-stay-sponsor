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
import { giftsFor, views } from "./store.js";
import { renderFeed, renderHow, renderPet, renderSponsoring, renderMessage } from "./views.js";
import { el } from "./dom.js";

const view = document.getElementById("view");
const langBox = document.getElementById("lang");
const ctx = { stay: null, catalog: [], pets: [], byId: new Map() };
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

/** Goal, funding and feed score for every pet (cheap: predictions are computed once). */
export function enrich() {
  ctx.pets = ctx.catalog.map((p, i) => {
    const pred = ctx.preds[i], need = ctx.needs[i];
    const waited = p.demo.listed_days_ago;
    const goal = fundingGoal(p, pred.proba, { horizon: MONTH, waited }, ctx.stay.cost);
    const mine = giftsFor(p.PetID);
    const raised = p.demo.ledger.filter((g) => g.days_ago < MONTH).reduce((a, g) => a + g.amount, 0)
      + mine.reduce((a, g) => a + g.amount, 0);
    const share = Math.min(raised / Math.max(goal.goal, 1), 1);
    // Need now = P(still waiting at day 100 | waited so far), on the standard presentation.
    const needNow = Math.min(need.proba[4] / Math.max(survival(need.proba, waited), 1e-9), 1);
    const seen = p.demo.impressions + views(p.PetID);
    const score = share >= 1 ? -1 : needNow * (1 - share) / (1 + seen / ROTATION);
    return { ...p, pred, need, goal, raised, share, needNow, score, mine };
  });
  ctx.byId = new Map(ctx.pets.map((p) => [p.PetID, p]));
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
  const m = hash.match(/^#\/pet\/([\w-]+)/);
  if (m) renderPet(view, ctx, m[1], { onChange: route });
  else if (hash.startsWith("#/sponsoring")) renderSponsoring(view, ctx, { onChange: route });
  else if (hash.startsWith("#/how")) renderHow(view);
  else renderFeed(view, ctx, { onChange: route });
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
    const [cost, labels, data] = await Promise.all(
      ["models/cost_config.json", "data/labels.json", "data/demo_pets.json"].map(json));
    ctx.catalog = data.pets;
    ctx.preds = ctx.catalog.map((p) => p.pred);
    ctx.needs = ctx.catalog.map((p) => p.need);
    const missing = ctx.catalog.map((p, i) => (p.pred && p.need ? -1 : i)).filter((i) => i >= 0);
    if (missing.length) {
      const models = await import("../models.js"); // ONNX only when a pet has no stored predictions
      const stay = await models.loadStay();
      const list = missing.map((i) => ctx.catalog[i]);
      const [preds, needs] = [await models.predict(stay, list), await models.needForAll(stay, list)];
      missing.forEach((i, k) => { ctx.preds[i] = preds[k]; ctx.needs[i] = needs[k]; });
    }
    ctx.stay = { cost, labels };
  } catch (err) {
    console.error(err);
    renderMessage(view, t("load.error"), true);
    return;
  }
  route();
  window.__donor = ctx; // for tests and debugging
})();
