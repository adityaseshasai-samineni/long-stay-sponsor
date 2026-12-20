// Donor views: feed, pet page, my sponsorships.
import { dateShort, t, locale } from "../i18n/index.js";
import { breedName, capitalise, listingName, nameInSentence, speciesLabel, stateName } from "../i18n/names.js";
import { goalItems, rm, shareBlock, waitBar, waitSummary } from "../assistant/card.js";
import { activePlans, addView, changePlan, clearHistory, daysSince, filters, gifts, markSeen, nowMs, plans,
  setFilter, unread, updates } from "./store.js";
import { remainingMedian, survival } from "../stay/careDays.js";
import { unpublish, verify } from "../published.js";
import { canReport, REVIEW_GOAL } from "../safeguards/limits.js";
import { addReview, clearReviews, decide, forget, openReviews, reportTimes, reviews } from "../safeguards/review.js";
import { openCheckout, planFor } from "./checkout.js";
import { adopt, refund, skipMonth } from "./simulate.js";
import { el } from "./dom.js";
import { placeholder } from "./photo.js";

/** A drawing for invented pets; the owner's own cover photo for a listing published on this device. */
const picture = (p) => (p.cover ? el("img", { src: p.cover, alt: "", class: "pet-placeholder" }) : placeholder(p));

const petName = listingName;
const many = (p) => p.Quantity > 1;
const stateOf = (ctx, p) => stateName(ctx.stay.labels.states.find((s) => s.id === p.State) ?? { id: p.State, name: "" });
const subline = (ctx, p) => [speciesLabel(p), t("age.short", { m: p.Age }), breedName(ctx.stay.labels, p), stateOf(ctx, p)]
  .filter(Boolean).join(t("list.sep"));

/** Wait from today for a pet already listed for a while (not the wait at listing time). */
const waitNow = (p) => waitSummary({ medianDay: remainingMedian(p.pred.proba, p.waited) });

/** Chance of waiting 100+ days for a pet that has already waited this long. */
const chanceNow = (p) => Math.min(p.pred.proba[4] / Math.max(survival(p.pred.proba, p.waited), 1e-9), 1);
const pct = (x) => `${Math.round(100 * x)}%`;
const LAST_KNOWN_DAY = 91; // past this day every pet still here is on its way to 100+
function waitChip(p) {
  const w = waitNow(p);
  return el("p", { class: `wait-chip band-${w.band}` }, p.waited >= LAST_KNOWN_DAY ? t("wait.bar.long") : t("wait.chance", { pct: pct(chanceNow(p)) }));
}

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
const PAGE = 24;
let shownCards = PAGE; // kept while moving between a pet and the feed
export function renderFeed(view, ctx, { onChange }) {
  const f = filters();
  const states = [...new Set(ctx.pets.map((p) => p.State))]
    .map((id) => ctx.stay.labels.states.find((s) => s.id === id)).filter(Boolean)
    .sort((a, b) => stateName(a).localeCompare(stateName(b), locale()));
  const shown = ctx.pets.filter((p) => !p.hidden)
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
      ? el("ul", { class: "feed" }, shown.slice(0, shownCards).map((p) => feedCard(ctx, p)))
      : el("p", { class: "empty" }, t("feed.empty")),
    shown.length > shownCards ? el("p", { class: "feed-more" }, el("button", { type: "button", class: "btn", onclick: () => {
      const from = shownCards;
      shownCards += PAGE;
      onChange();
      document.querySelectorAll(".pet-card h2 a")[from]?.focus({ preventScroll: true }); // keyboard users carry on at the first new pet
    } }, t("feed.more"))) : "");
}

/** What the smallest monthly amount does for this pet. */
function buys(p) {
  const { amount, share } = p.plan.options[0];
  return share === 1 ? t("feed.buysAll", { amount: rm(amount) }) : t("feed.buys", { amount: rm(amount), n: Math.max(Math.floor(amount / p.goal.daily_cost), 1) });
}

function feedCard(ctx, p) {
  const href = `#/pet/${p.PetID}`;
  return el("li", { class: "pet-card" + (p.share >= 1 ? " funded" : "") },
    el("a", { href, class: "pet-photo", tabindex: -1, "aria-hidden": "true" }, picture(p)),
    el("div", { class: "pet-body" },
      p.mine ? el("p", { class: "mine-chip" }, t("pub.chip")) : null,
      el("h2", {}, el("a", { href }, petName(p))),
      el("p", { class: "pet-sub" }, subline(ctx, p)),
      waitChip(p),
      progress(p),
      el("p", { class: "hint" }, t("feed.listed", { n: p.waited })),
      p.share < 1 ? el("p", { class: "buys" }, buys(p)) : null,
      p.share < 1 ? el("a", { class: "btn primary", href }, planFor(p.PetID) ? t("feed.sponsoring")
        : t("feed.sponsor", { name: nameInSentence(p) })) : null));
}

// ------------------------------------------------------------------ pet page
const onceAmounts = (p) => {
  const remaining = Math.max(Math.round(p.goal.goal - p.raised), 0);
  return [
    [t(many(p) ? "amt.weekGroup" : "amt.week", { n: p.Quantity }), Math.max(5, Math.round(p.goal.daily_cost * 7))],
    p.goal.one_off_items.vaccination >= 1
      ? [many(p) ? t("item.forPets", { item: t("amt.vaccination"), n: p.Quantity }) : t("amt.vaccination"), Math.round(p.goal.one_off_items.vaccination)] : null,
    remaining >= 5 ? [t("amt.month"), remaining] : null,
  ].filter(Boolean);
};
const monthlyAmounts = (p) => p.plan.options.map((o) => [o.share === 1 ? t("plan.all") : t("plan.share", { pct: `${Math.round(100 * o.share)}%` }), o.amount]);

/** Why the monthly amount is what it is: the chance this pet is still waiting each month. */
function planNote(p) {
  const list = p.plan.checkpoints.map((c) => t("plan.chance", { pct: `${Math.round(100 * c.p)}%`, n: c.month })).join(t("list.sep"));
  return el("div", { class: "plan-note" },
    el("p", {}, t("plan.note", { full: rm(p.plan.full) })),
    el("p", { class: "hint" }, list ? t("plan.checkpoints", { list }) : "", list ? " " : "",
      p.plan.checkpoints.length < 3 ? t("plan.beyond") : ""));
}

/** Amount picker: every month until adopted, or one gift. */
function giveForm(ctx, p, onChange) {
  let monthly = !planFor(p.PetID);
  let chosen = 0;
  const cta = el("button", { type: "button", class: "btn primary big", onclick: () => openCheckout(ctx, p, chosen, onChange, { monthly }) });
  const label = () => { cta.textContent = t(monthly ? "plan.cta" : "pet.sponsorCta", { amount: rm(chosen) }); };
  const box = el("div", {});
  const fill = () => {
    const amounts = monthly ? monthlyAmounts(p) : onceAmounts(p);
    chosen = amounts[0][1];
    const other = el("input", { type: "number", inputmode: "numeric", min: 5, max: 5000, step: 1, class: "amount-other",
      "aria-label": t("amt.other"), placeholder: "RM",
      oninput: (e) => { chosen = Number(e.target.value) || 0; label(); },
      onfocus: () => { for (const r of box.querySelectorAll("input[type=radio]")) r.checked = r.value === "other"; } });
    box.replaceChildren(
      el("fieldset", { class: "amounts" }, el("legend", {}, t(monthly ? "plan.choose" : "pet.chooseAmount")),
        el("div", { class: "amount-options" },
          amounts.map(([text, v], i) => el("label", { class: "amount" },
            el("input", { type: "radio", name: "amount", value: String(v), checked: i === 0, onchange: () => { chosen = v; label(); } }),
            el("span", {}, el("strong", {}, rm(v)), el("small", {}, text)))),
          el("label", { class: "amount" },
            el("input", { type: "radio", name: "amount", value: "other",
              onchange: () => { other.focus(); chosen = Number(other.value) || 0; label(); } }),
            el("span", {}, el("small", {}, t("amt.other")), other)))),
      ...(monthly ? [planNote(p)] : []));
    label();
  };
  fill();
  const freq = el("fieldset", { class: "freq" }, el("legend", { class: "visually-hidden" }, t("freq.legend")),
    el("div", { class: "seg-options" }, [[true, "freq.monthly"], [false, "freq.once"]].map(([v, key]) =>
      el("label", { class: "seg" },
        el("input", { type: "radio", name: "freq", value: String(v), checked: monthly === v, onchange: () => { monthly = v; fill(); } }),
        el("span", {}, t(key))))));
  return [planFor(p.PetID) ? null : freq, box, cta];
}

/** For a listing published on this device: where it ranks, and a way to take it down. */
function mineNote(ctx, p, reload) {
  const open = ctx.pets.filter((x) => !x.hidden).sort((a, b) => b.score - a.score);
  return el("section", { class: "mine-note" },
    el("p", {}, el("strong", {}, t(p.mine ? "pub.chip" : "pub.chipOther")), " ", p.hidden ? null : t("pub.rank", { n: open.indexOf(p) + 1, total: open.length })),
    p.verified ? null : el("p", { class: "hint" }, t("pub.unverified"), " ",
      el("button", { type: "button", class: "link", onclick: () => { verify(p.PetID); reload(); } }, t("pub.verify"))),
    el("button", { type: "button", class: "link quiet", onclick: () => {
      const plan = planFor(p.PetID);
      if (plan) changePlan(plan.id, { status: "ended" }); // no payments for a listing that is gone
      unpublish(p.PetID); forget(p.PetID); location.hash = "#/"; reload(); } }, t("pub.remove")));
}

const REASONS = ["copied", "money", "welfare", "gone", "other"];
/** Report a concern: a reason and an optional note, stored in the review queue. */
function reportForm(p, onChange) {
  const box = el("div", { class: "report" });
  const open = el("button", { type: "button", class: "link quiet", onclick: () => {
    if (!canReport(reportTimes())) { box.replaceChildren(el("p", { class: "note", role: "status" }, t("report.limit"))); return; }
    const note = el("input", { id: "report-note", type: "text", maxlength: 200 });
    const form = el("form", { onsubmit: (e) => {
      e.preventDefault();
      addReview({ petId: p.PetID, kind: "report", reason: form.querySelector("input:checked").value, note: note.value.trim() });
      onChange();
      document.querySelector(".review-note")?.scrollIntoView({ block: "center" });
    } },
    el("fieldset", { class: "field methods" }, el("legend", {}, t("report.title")),
      REASONS.map((r, i) => el("label", { class: "method" }, el("input", { type: "radio", name: "reason", value: r, checked: i === 0 }), el("span", {}, t(`report.${r}`))))),
    el("div", { class: "field" }, el("label", { for: "report-note" }, t("report.note")), note),
    el("div", { class: "demo-buttons" }, el("button", { type: "submit", class: "btn primary" }, t("report.send")),
      el("button", { type: "button", class: "btn", onclick: () => box.replaceChildren(open) }, t("co.cancel"))));
    box.replaceChildren(form);
    form.querySelector("input").focus();
  } }, t("pet.report"));
  box.append(open);
  return box;
}

export function renderPet(view, ctx, id, { onChange, reload }) {
  const p = ctx.byId.get(id);
  if (!p) {
    view.replaceChildren(el("p", { class: "empty" }, t("pet.notFound"), " ", el("a", { href: "#/" }, t("pet.back"))));
    return;
  }
  if (!renderPet.viewed?.has(id)) { addView(id); (renderPet.viewed ??= new Set()).add(id); }
  const name = petName(p);
  const w = waitNow(p);
  const plan = planFor(p.PetID);

  const ledger = [
    ...p.gifts.map((g) => ({ who: g.who || t("pet.you"), amount: g.amount, days: daysSince(g.at), you: true })),
    ...p.ledger.map((g) => ({ who: g.who === "Anonymous" ? t("pet.anonymous") : g.who, amount: g.amount, days: g.days_ago })),
  ].sort((a, b) => a.days - b.days);

  const items = goalItems(p.goal, p);

  view.replaceChildren(
    el("p", { class: "back" }, el("a", { href: "#/" }, "← ", t("pet.back"))),
    el("article", { class: "pet-page" },
      el("figure", { class: "gallery" }, picture(p),
        el("figcaption", { class: "hint" }, t(p.cover ? "pub.photo" : p.local ? "pub.drawing" : "photo.placeholder"))),
      el("div", { class: "pet-main" },
        el("h1", {}, name),
        el("p", { class: "pet-sub" }, subline(ctx, p)),
        p.local ? mineNote(ctx, p, reload) : null,
        p.review ? el("p", { class: "review-note" }, t(`pet.${p.review}`)) : null,
        p.adopted ? el("p", { class: "adopted-note" }, capitalise(t("pet.adopted", { name: nameInSentence(p), many: many(p) }))) : null,
        p.hidden ? null : el("section", { class: "pet-wait" },
          el("h2", {}, t("wait.title")),
          el("p", { class: "wait-headline" }, w.short),
          p.waited >= LAST_KNOWN_DAY ? null : el("p", { class: "wait-line" },
            p.waited ? t("wait.now", { n: p.waited, pct: pct(chanceNow(p)) }) : t("wait.stillWaiting", { pct: pct(p.pred.pLongStay) })),
          el("p", { class: "hint" }, t("wait.fromListing")),
          waitBar(p.pred.proba),
          el("p", { class: "hint" }, `${t("feed.listed", { n: p.waited })}. ${t("pet.need", { pct: p.need.percentile })}`)),
        p.hidden ? null : el("section", { class: "pet-goal" },
          el("h2", {}, many(p) ? t("goal.titleGroup", { n: p.Quantity }) : t("goal.title")),
          many(p) ? el("p", { class: "hint" }, t("goal.each", { each: rm(p.goal.goal / p.Quantity) })) : null,
          progress(p, { short: true }),
          el("table", { class: "goal-items" }, el("tbody", {},
            [...items, [t("item.care", { days: p.goal.care_days.toFixed(0), daily: "RM" + p.goal.daily_cost.toFixed(2) }), p.goal.care_cost]]
              .map(([k, v]) => el("tr", {}, el("th", {}, k), el("td", {}, rm(v)))))),
          el("p", { class: "hint" }, t(`prices.${p.carer ?? "shelter"}`)),
          plan ? el("p", { class: "note funded-note" }, t("pet.youMonthly", { amount: rm(plan.amount) }), " ", el("a", { href: "#/sponsoring" }, t("co.seeUpdates"))) : null,
          p.share < 1 ? giveForm(ctx, p, onChange) : el("p", { class: "note funded-note" }, capitalise(t("pet.fullyFunded", { name: nameInSentence(p), many: many(p) })))),
        el("section", { class: "pet-story" },
          el("h2", {}, t("pet.fromRescuer")),
          el("p", { class: "story" }, p.Description),
          p.local ? null : el("p", { class: "hint" }, t("pet.rescuer", { n: p.rescuer_listings })),
          el("p", { class: "hint" }, t(p.verified ? "pet.verified" : "pet.unverified"), " ", el("a", { href: "#/how" }, t("how.link"), "."))),
        el("section", { class: "pet-ledger" },
          el("h2", {}, t("pet.ledger")),
          ledger.length
            ? el("ul", { class: "ledger" }, ledger.map((g) => el("li", { class: g.you ? "you" : "" },
                el("span", {}, g.who), el("span", { class: "hint" }, t("pet.daysAgo", { n: g.days })), el("strong", {}, rm(g.amount)))))
            : el("p", { class: "hint" }, t("pet.ledgerEmpty"))),
        p.hidden ? null : shareBlock({ l: p, labels: ctx.stay.labels, pred: p.pred, goal30: p.goal, name }),
        p.review ? null : reportForm(p, onChange))));
}

// ------------------------------------------------------------------ how it works
const HOW = ["why", "monthly", "collect", "verify", "payout", "adopted", "fees", "checks", "demo"];
export function renderHow(view) {
  view.replaceChildren(
    el("p", { class: "back" }, el("a", { href: "#/" }, "← ", t("pet.back"))),
    el("article", { class: "how-page" },
      el("h1", {}, t("how.title")),
      el("p", { class: "lede" }, t("how.lede")),
      HOW.map((k) => el("section", { class: k === "demo" ? "how-demo" : null },
        el("h2", {}, t(`how.${k}.h`)), el("p", {}, t(`how.${k}.p`)),
        k === "checks" ? el("p", {}, el("a", { href: "#/review" }, t("review.link"))) : null))));
}

// ------------------------------------------------------------------ review queue (demo: you play PetFinder.my's reviewer)
export function renderReview(view, ctx, { onChange }) {
  const pic = (p) => el("figure", {}, el("a", { href: `#/pet/${p.PetID}` }, picture(p)), el("figcaption", {}, petName(p)));
  const waiting = new Map();
  for (const r of openReviews()) if (ctx.byId.has(r.petId)) waiting.set(r.petId, [...(waiting.get(r.petId) ?? []), r]);
  const why = (r) => {
    const name = ctx.byId.has(r.otherId) ? nameInSentence(ctx.byId.get(r.otherId)) : t("name.removed");
    return el("li", {}, r.kind === "report" ? t("review.report", { reason: t(`report.${r.reason}`) }) : t(`review.${r.kind}`, { name, max: rm(REVIEW_GOAL) }),
      r.note ? el("q", {}, r.note) : null);
  };
  const card = ([id, rs]) => {
    const p = ctx.byId.get(id), other = ctx.byId.get(rs.find((r) => r.otherId)?.otherId);
    return el("li", { class: "review-card" },
      el("div", { class: "review-pics" }, pic(p), other ? pic(other) : null),
      el("ul", { class: "review-why" }, rs.map(why)),
      rs.some((r) => r.kind === "text") && other ? el("div", { class: "review-texts" }, el("p", {}, p.Description), el("p", {}, other.Description)) : null,
      el("div", { class: "demo-buttons" },
        el("button", { type: "button", class: "btn primary", onclick: () => { decide(id, "fine"); onChange(); } }, t("review.ok")),
        el("button", { type: "button", class: "btn", onclick: () => { refund(ctx, p); decide(id, "removed"); onChange(); } }, t("review.remove"))));
  };
  const done = reviews().filter((r) => r.status !== "open" && ctx.byId.has(r.petId)).reverse();
  view.replaceChildren(
    el("p", { class: "back" }, el("a", { href: "#/" }, "← ", t("pet.back"))),
    el("article", { class: "spon" },
      el("section", { class: "feed-head" }, el("h1", {}, t("review.title")), el("p", { class: "lede" }, t("review.lede"))),
      waiting.size ? el("ul", { class: "plan-list" }, [...waiting].map(card)) : el("p", { class: "empty" }, t("review.empty")),
      done.length ? el("section", {}, el("h2", {}, t("review.done")), el("ul", { class: "ledger" }, done.map((r) =>
        el("li", {}, petLink(ctx, r.petId), el("span", { class: "hint" }, t(r.status === "fine" ? "review.okDone" : "review.removeDone"))))),
        el("p", {}, el("button", { type: "button", class: "link quiet", onclick: () => { clearReviews(); onChange(); } }, t("review.reset")))) : null,
      el("section", { class: "how-demo" }, el("h2", {}, t("review.test.h")), el("p", {}, t("review.test.p")))));
}

// ------------------------------------------------------------------ my sponsorships
const ITEM = { vaccination: "item.vaccination", deworming: "item.deworming", sterilisation: "item.sterilisation", injury_treatment: "item.injury" };
const petLink = (ctx, id) => { const p = ctx.byId.get(id); return p ? el("a", { href: `#/pet/${id}` }, petName(p)) : el("span", {}, capitalise(t("name.removed"))); };

/** A translated sentence with {name} as a link to the pet. */
function withName(ctx, id, key, vars) {
  const p = ctx.byId.get(id);
  const [before, after = ""] = t(key, { ...vars, many: p ? many(p) : false, name: "\u0000" }).split("\u0000");
  const name = p ? nameInSentence(p) : t("name.removed");
  const shown = before ? name : capitalise(name);
  return el("p", {}, before, p ? el("a", { href: `#/pet/${id}` }, shown) : shown, after);
}

function planCard(ctx, plan, { onChange, undoable }) {
  const p = ctx.byId.get(plan.petId);
  if (!p) return null;
  return el("li", { class: "plan-card" },
    el("a", { href: `#/pet/${p.PetID}`, class: "plan-pic", tabindex: -1, "aria-hidden": "true" }, picture(p)),
    el("div", { class: "plan-body" },
      el("h3", {}, petLink(ctx, p.PetID)),
      el("p", { class: "plan-amount" }, t("spon.perMonth", { amount: rm(plan.amount) })),
      waitChip(p),
      el("p", { class: "hint" }, t("spon.nextPay", { date: dateShort(nowMs(plan.next)) })),
      el("p", { class: "hint" }, t(plan.onAdopt === "move" ? "spon.willMove" : "spon.willStop")),
      el("button", { type: "button", class: "link quiet", onclick: () => undoable(changePlan(plan.id, { status: "ended" }), "spon.stopped") }, t("spon.stop"))));
}

function updateItem(ctx, u, fresh) {
  const p = ctx.byId.get(u.petId);
  const date = (d) => dateShort(nowMs(d));
  const vars = { n: u.days, amount: rm(u.amount ?? 0), date: date(u.next ?? 0), item: u.item ? t(ITEM[u.item]) : "",
    from: ctx.byId.has(u.fromId) ? nameInSentence(ctx.byId.get(u.fromId)) : "" };
  return el("li", { class: `update ${u.kind}${fresh ? " fresh" : ""}` },
    el("p", { class: "hint" }, date(u.day)),
    withName(ctx, u.petId, `upd.${u.kind}`, vars),
    u.kind === "waiting" && p && !p.adopted ? shareBlock({ l: p, labels: ctx.stay.labels, pred: p.pred, goal30: p.goal, name: petName(p) }) : null);
}

export function renderSponsoring(view, ctx, { onChange, refresh }) {
  const all = [...updates()].map((u, i) => ({ u, i })).sort((a, b) => b.u.day - a.u.day || b.i - a.i);
  const firstUnread = updates().length - unread();
  const undoable = (undo, key) => {
    onChange();
    view.append(el("p", { class: "undo", role: "status" }, t(key), " ",
      el("button", { type: "button", class: "link", onclick: () => { undo(); onChange(); } }, t("spon.undo"))));
  };
  if (!gifts().length && !plans().length) {
    view.replaceChildren(el("section", { class: "feed-head" }, el("h1", {}, t("spon.h1")),
      el("p", { class: "empty" }, t("spon.empty")), el("a", { class: "btn primary", href: "#/" }, t("spon.browse"))));
    return;
  }
  const running = activePlans();
  const helped = new Set(gifts().map((g) => g.petId));
  const home = [...helped].filter((id) => ctx.byId.get(id)?.adopted).length;
  const total = gifts().reduce((a, g) => a + g.amount, 0);
  const first = running.map((x) => ctx.byId.get(x.petId)).find(Boolean) ?? [...helped].map((id) => ctx.byId.get(id)).find((p) => p && !p.adopted);
  const list = [...gifts()].sort((a, b) => b.at - a.at);

  view.replaceChildren(el("div", { class: "spon" },
    el("section", { class: "feed-head" }, el("h1", {}, t("spon.h1")),
      el("p", { class: "lede" }, t("spon.summary", { amount: rm(total), n: helped.size, home }))),
    running.length ? el("section", {}, el("h2", {}, t("spon.monthly")),
      el("ul", { class: "plan-list" }, running.map((x) => planCard(ctx, x, { onChange, undoable })))) : null,
    el("section", { class: "demo-time" },
      el("h2", {}, t("demo.time.h", { date: dateShort(nowMs()) })),
      el("p", {}, t("demo.time.p")),
      el("div", { class: "demo-buttons" },
        el("button", { type: "button", class: "btn", onclick: () => { skipMonth(ctx, refresh); onChange(); } }, t("demo.time.skip")),
        first ? el("button", { type: "button", class: "btn", onclick: () => { adopt(ctx, first); onChange(); } }, t("demo.time.adopt", { name: nameInSentence(first) })) : null)),
    el("section", {}, el("h2", {}, t("spon.updates")),
      el("ul", { class: "updates" }, all.map(({ u, i }) => updateItem(ctx, u, i >= firstUnread)))),
    el("section", {}, el("h2", {}, t("spon.payments")),
      el("ul", { class: "ledger" }, list.map((g) => el("li", {},
        petLink(ctx, g.petId), el("span", { class: "hint" }, t("pet.daysAgo", { n: daysSince(g.at) })), el("strong", {}, rm(g.amount))))),
      el("p", {}, el("button", { type: "button", class: "link quiet", onclick: () => undoable(clearHistory(), "spon.cleared") }, t("spon.clear"))))));
  markSeen();
}
