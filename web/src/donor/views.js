// Donor views: feed, pet page, my sponsorships.
import { t, locale } from "../i18n/index.js";
import { breedName, listingName, speciesLabel, stateName } from "../i18n/names.js";
import { goalItems, rm, shareBlock, waitBar, waitSummary } from "../assistant/card.js";
import { addView, clearHistory, filters, gifts, setFilter } from "./store.js";
import { remainingMedian } from "../stay/careDays.js";
import { openCheckout } from "./checkout.js";
import { el } from "./dom.js";
import { placeholder } from "./photo.js";

const petName = listingName;
const many = (p) => p.Quantity > 1;
const stateOf = (ctx, p) => stateName(ctx.stay.labels.states.find((s) => s.id === p.State) ?? { id: p.State, name: "" });
const subline = (ctx, p) => [speciesLabel(p), t("age.short", { m: p.Age }), breedName(ctx.stay.labels, p), stateOf(ctx, p)]
  .filter(Boolean).join(t("list.sep"));

/** Wait from today for a pet already listed for a while (not the wait at listing time). */
const waitNow = (p) => waitSummary({ medianDay: remainingMedian(p.pred.proba, p.demo.listed_days_ago) });

export function renderMessage(view, text, error = false) {
  view.replaceChildren(el("p", { class: error ? "error" : "loading" }, text));
}

function progress(p, { short = false } = {}) {
  const pct = Math.round(100 * p.share);
  return el("div", { class: "progress" + (p.share >= 1 ? " done" : "") },
    el("div", { class: "progress-bar", role: "progressbar", "aria-valuemin": 0, "aria-valuemax": 100, "aria-valuenow": pct,
      "aria-label": t("pet.progress", { raised: rm(p.raised), goal: rm(p.goal.goal) }) },
    el("span", { style: `width:${Math.max(pct, 2)}%` })),
    el("p", { class: "progress-text" },
      p.share >= 1 ? t("feed.fullyFunded")
        : [el("strong", {}, t("feed.funded", { raised: rm(p.raised), goal: rm(p.goal.goal) })), short ? null : " ", short ? null : many(p) ? t("feed.forMonthGroup", { n: p.Quantity }) : t("feed.forMonth")]));
}

// ------------------------------------------------------------------ feed
export function renderFeed(view, ctx, { onChange }) {
  const f = filters();
  const states = [...new Set(ctx.pets.map((p) => p.State))]
    .map((id) => ctx.stay.labels.states.find((s) => s.id === id)).filter(Boolean)
    .sort((a, b) => stateName(a).localeCompare(stateName(b), locale()));
  const shown = ctx.pets
    .filter((p) => f.species === "all" || String(p.Type) === f.species)
    .filter((p) => f.state === "all" || String(p.State) === f.state)
    .sort((a, b) => b.score - a.score);

  const speciesSeg = el("fieldset", { class: "filter-seg" }, el("legend", { class: "visually-hidden" }, t("filter.species")),
    el("div", { class: "seg-options" }, [["all", "filter.all"], ["2", "filter.cats"], ["1", "filter.dogs"]].map(([v, key]) =>
      el("label", { class: "seg" },
        el("input", { type: "radio", name: "species", value: v, checked: f.species === v,
          onchange: () => { setFilter("species", v); onChange(); } }),
        el("span", {}, t(key))))));
  const stateSel = el("label", { class: "filter-state" }, el("span", { class: "visually-hidden" }, t("filter.state")),
    el("select", { onchange: (e) => { setFilter("state", e.target.value); onChange(); } },
      el("option", { value: "all", selected: f.state === "all" }, t("filter.allStates")),
      states.map((s) => el("option", { value: String(s.id), selected: f.state === String(s.id) }, stateName(s)))));

  view.replaceChildren(
    el("section", { class: "feed-head" },
      el("h1", {}, t("feed.h1")),
      el("p", { class: "lede" }, t("feed.lede")),
      el("div", { class: "filters" }, speciesSeg, stateSel),
      el("p", { class: "hint" }, `${t("feed.count", { n: shown.length })}. ${t("feed.order")}`)),
    shown.length
      ? el("ul", { class: "feed" }, shown.map((p) => feedCard(ctx, p, onChange)))
      : el("p", { class: "empty" }, t("feed.empty")));
}

function feedCard(ctx, p, onChange) {
  const w = waitNow(p);
  const href = `#/pet/${p.PetID}`;
  return el("li", { class: "pet-card" + (p.share >= 1 ? " funded" : "") },
    el("a", { href, class: "pet-photo", tabindex: -1, "aria-hidden": "true" },
      placeholder(p)),
    el("div", { class: "pet-body" },
      el("h2", {}, el("a", { href }, petName(p))),
      el("p", { class: "pet-sub" }, subline(ctx, p)),
      el("p", { class: `wait-chip band-${w.band}` }, w.bar),
      progress(p),
      el("p", { class: "hint" }, t("feed.listed", { n: p.demo.listed_days_ago })),
      p.share < 1
        ? el("button", { type: "button", class: "btn primary", onclick: () => openCheckout(ctx, p, Math.max(5, Math.round(p.goal.daily_cost * 7)), onChange) }, t("feed.sponsor"))
        : null));
}

// ------------------------------------------------------------------ pet page
export function renderPet(view, ctx, id, { onChange }) {
  const p = ctx.byId.get(id);
  if (!p) {
    view.replaceChildren(el("p", { class: "empty" }, t("pet.notFound"), " ", el("a", { href: "#/" }, t("pet.back"))));
    return;
  }
  if (!renderPet.viewed?.has(id)) { addView(id); (renderPet.viewed ??= new Set()).add(id); }
  const name = petName(p);
  const w = waitNow(p);
  const remaining = Math.max(Math.round(p.goal.goal - p.raised), 0);
  const amounts = [
    [many(p) ? "amt.weekGroup" : "amt.week", Math.max(5, Math.round(p.goal.daily_cost * 7))],
    p.goal.one_off_items.vaccination >= 1 ? ["amt.vaccination", Math.round(p.goal.one_off_items.vaccination)] : null,
    remaining >= 5 ? ["amt.month", remaining] : null,
  ].filter(Boolean);
  let chosen = amounts[0][1];
  const other = el("input", { type: "number", inputmode: "numeric", min: 5, max: 5000, step: 1, class: "amount-other",
    "aria-label": t("amt.other"), placeholder: "RM",
    oninput: (e) => { chosen = Number(e.target.value) || 0; cta.textContent = t("pet.sponsorCta", { amount: rm(chosen) }); },
    onfocus: () => { for (const r of amountBox.querySelectorAll("input[type=radio]")) r.checked = r.value === "other"; } });
  const amountBox = el("fieldset", { class: "amounts" }, el("legend", {}, t("pet.chooseAmount")),
    el("div", { class: "amount-options" },
      amounts.map(([key, v], i) => el("label", { class: "amount" },
        el("input", { type: "radio", name: "amount", value: String(v), checked: i === 0,
          onchange: () => { chosen = v; cta.textContent = t("pet.sponsorCta", { amount: rm(chosen) }); } }),
        el("span", {}, el("strong", {}, rm(v)), el("small", {}, key === "amt.vaccination" && many(p) ? t("item.forPets", { item: t(key), n: p.Quantity }) : t(key, { n: p.Quantity }))))),
      el("label", { class: "amount" },
        el("input", { type: "radio", name: "amount", value: "other",
          onchange: () => { other.focus(); chosen = Number(other.value) || 0; } }),
        el("span", {}, el("small", {}, t("amt.other")), other))));
  const cta = el("button", { type: "button", class: "btn primary big",
    onclick: () => openCheckout(ctx, p, chosen, onChange) }, t("pet.sponsorCta", { amount: rm(chosen) }));

  const ledger = [
    ...p.mine.map((g) => ({ who: g.who || t("pet.you"), amount: g.amount, days: Math.floor((Date.now() - g.at) / 864e5), you: true })),
    ...p.demo.ledger.map((g) => ({ who: g.who === "Anonymous" ? t("pet.anonymous") : g.who, amount: g.amount, days: g.days_ago })),
  ].sort((a, b) => a.days - b.days);

  const items = goalItems(p.goal, p);
  const report = el("button", { type: "button", class: "link quiet",
    onclick: (e) => { e.target.replaceWith(el("p", { class: "note", role: "status" }, t("pet.reported"))); } }, t("pet.report"));

  view.replaceChildren(
    el("p", { class: "back" }, el("a", { href: "#/" }, "← ", t("pet.back"))),
    el("article", { class: "pet-page" },
      el("figure", { class: "gallery" }, placeholder(p), el("figcaption", { class: "hint" }, t("photo.placeholder"))),
      el("div", { class: "pet-main" },
        el("h1", {}, name),
        el("p", { class: "pet-sub" }, subline(ctx, p)),
        el("section", { class: "pet-wait" },
          el("h2", {}, t("wait.title")),
          el("p", { class: "wait-headline" }, w.short),
          el("p", { class: "wait-line" }, `${w.line} ${t("wait.stillWaiting", { pct: `${Math.round(100 * p.pred.pLongStay)}%` })}`.trim()),
          waitBar(p.pred.proba),
          el("p", { class: "hint" }, `${t("feed.listed", { n: p.demo.listed_days_ago })}. ${t("pet.need", { pct: p.need.percentile })}`)),
        el("section", { class: "pet-goal" },
          el("h2", {}, many(p) ? t("goal.titleGroup", { n: p.Quantity }) : t("goal.title")),
          many(p) ? el("p", { class: "hint" }, t("goal.each", { each: rm(p.goal.goal / p.Quantity) })) : null,
          progress(p, { short: true }),
          el("table", { class: "goal-items" }, el("tbody", {},
            [...items, [t("item.care", { days: p.goal.care_days.toFixed(0), daily: "RM" + p.goal.daily_cost.toFixed(2) }), p.goal.care_cost]]
              .map(([k, v]) => el("tr", {}, el("th", {}, k), el("td", {}, rm(v)))))),
          p.share < 1 ? [amountBox, cta] : el("p", { class: "note funded-note" }, t("pet.fullyFunded", { name }))),
        el("section", { class: "pet-story" },
          el("h2", {}, t("pet.fromRescuer")),
          el("p", { class: "story" }, p.Description),
          el("p", { class: "hint" }, t("pet.rescuer", { n: p.rescuer_listings })),
          el("p", { class: "hint" }, t("pet.verifyNote"), " ", el("a", { href: "#/how" }, t("how.link"), "."))),
        el("section", { class: "pet-ledger" },
          el("h2", {}, t("pet.ledger")),
          ledger.length
            ? el("ul", { class: "ledger" }, ledger.map((g) => el("li", { class: g.you ? "you" : "" },
                el("span", {}, g.who), el("span", { class: "hint" }, t("pet.daysAgo", { n: g.days })), el("strong", {}, rm(g.amount)))))
            : el("p", { class: "hint" }, t("pet.ledgerEmpty"))),
        shareBlock({ l: p, labels: ctx.stay.labels, pred: p.pred, goal30: p.goal, name }),
        el("p", {}, report))));
}

// ------------------------------------------------------------------ how it works
const HOW = ["collect", "verify", "payout", "adopted", "fees", "checks", "demo"];
export function renderHow(view) {
  view.replaceChildren(
    el("p", { class: "back" }, el("a", { href: "#/" }, "← ", t("pet.back"))),
    el("article", { class: "how-page" },
      el("h1", {}, t("how.title")),
      el("p", { class: "lede" }, t("how.lede")),
      HOW.map((k) => el("section", { class: k === "demo" ? "how-demo" : null },
        el("h2", {}, t(`how.${k}.h`)), el("p", {}, t(`how.${k}.p`))))));
}

// ------------------------------------------------------------------ my sponsorships
export function renderSponsoring(view, ctx, { onChange }) {
  const mine = [...gifts()].sort((a, b) => b.at - a.at);
  const total = mine.reduce((a, g) => a + g.amount, 0);
  const body = mine.length
    ? [el("p", { class: "lede" }, t("spon.total", { amount: rm(total) })),
      el("ul", { class: "ledger" }, mine.map((g) => {
        const p = ctx.byId.get(g.petId);
        const when = t("pet.daysAgo", { n: Math.floor((Date.now() - g.at) / 864e5) });
        return el("li", { class: "you" }, el("a", { href: `#/pet/${g.petId}` },
          t("spon.item", { amount: rm(g.amount), name: p ? petName(p) : g.petId, when })));
      })),
      el("button", { type: "button", class: "link quiet", onclick: () => {
        const undo = clearHistory();
        onChange();
        view.append(el("p", { class: "undo", role: "status" }, t("spon.cleared"), " ",
          el("button", { type: "button", class: "link", onclick: () => { undo(); onChange(); } }, t("spon.undo"))));
      } }, t("spon.clear"))]
    : [el("p", { class: "empty" }, t("spon.empty")), el("a", { class: "btn primary", href: "#/" }, t("spon.browse"))];
  view.replaceChildren(el("section", { class: "feed-head" }, el("h1", {}, t("spon.h1")), body));
}
