// The kennel card: the live summary beside the form. All text comes from src/i18n.
import { t } from "../i18n/index.js";
import { breedName, listingName, speciesLabel, stateName } from "../i18n/names.js";

export const rm = (x) => "RM" + Math.round(x).toLocaleString("en-MY");
const rm2 = (x) => "RM" + x.toFixed(2);
const pct = (x) => `${Math.round(100 * x)}%`;

export function waitSummary(pred) {
  const d = pred.medianDay;
  const band = d <= 7 ? "week" : d <= 30 ? "month" : d <= 91 ? "quarter" : "long";
  return { band, short: t(`wait.short.${band}`), bar: t(`wait.bar.${band}`), line: t(`wait.line.${band}`) };
}

const h = (tag, cls, ...kids) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  e.append(...kids.flat().filter((k) => k != null && k !== false));
  return e;
};

export function waitBar(proba) {
  const bar = h("div", "wait-bar");
  bar.setAttribute("role", "img");
  bar.setAttribute("aria-label", t("wait.aria", { list: proba.map((p, k) => `${t(`wait.w${k}`)} ${pct(p)}`).join(", ") }));
  proba.forEach((p, k) => {
    const s = h("span", `seg-${k}`);
    s.style.flexGrow = String(Math.max(p, 0.001));
    bar.append(s);
  });
  const legend = h("dl", "wait-legend", proba.map((p, k) =>
    h("div", `wl wl-${k}`, h("dt", null, t(`wait.l${k}`)), h("dd", null, pct(p)))));
  return [bar, legend];
}

export function goalItems(goal30, l) {
  const items = goal30.one_off_items;
  const qty = Math.max(l.Quantity, 1);
  const label = (key) => (qty > 1 ? t("item.forPets", { item: t(key), n: qty }) : t(key));
  return [
    ["item.vaccination", items.vaccination],
    ["item.deworming", items.deworming],
    ["item.sterilisation", items.sterilisation],
    ["item.injury", items.injury_treatment],
  ].filter(([, v]) => v >= 0.5).map(([k, v]) => [label(k), v]);
}

function goalBlock(goal30, goal90, l) {
  const rows = goalItems(goal30, l);
  rows.push([t("item.care", { days: goal30.care_days.toFixed(0), daily: rm2(goal30.daily_cost) }), goal30.care_cost]);
  return h("section", "card-goal",
    h("h3", null, l.Quantity > 1 ? t("goal.titleGroup", { n: l.Quantity }) : t("goal.title")),
    h("p", "goal-figure", rm(goal30.goal)),
    l.Quantity > 1 ? h("p", "goal-range", t("goal.each", { each: rm(goal30.goal / l.Quantity) })) : null,
    // Nearly certain to stay the whole month: there is no range worth showing.
    goal30.goal_p90 - goal30.goal_p10 < 5 ? null : h("p", "goal-range", t("goal.range", { lo: rm(goal30.goal_p10), hi: rm(goal30.goal_p90) })),
    h("table", "goal-items",
      h("tbody", null, rows.map(([k, v]) => h("tr", null, h("th", null, k), h("td", null, rm(v)))))),
    h("p", "goal-note", t("goal.note", { g90: rm(goal90.goal), prices: t(`prices.${l.carer ?? "shelter"}`) })));
}

/** WhatsApp is how Malaysian rescuers raise vet money (reports/kyc_malaysia.md). The link
 *  opens WhatsApp with a drafted message; nothing is sent unless the user sends it there. */
export function shareBlock({ l, labels, pred, goal30, name }) {
  const items = goalItems(goal30, l).map(([k, v]) => `${k} ${rm(v)}`).join(t("list.sep"));
  const text = t("share.msg", {
    name, species: t(`species.${l.Type}`), age: t("age.words", { m: l.Age }),
    state: stateName(labels.states.find((s) => s.id === l.State) ?? { id: l.State, name: "" }),
    wait: waitSummary(pred).short, goal: rm(goal30.goal), items,
  });
  const a = h("a", "share-button", t("share.button"));
  Object.assign(a, { href: "https://wa.me/?text=" + encodeURIComponent(text), target: "_blank", rel: "noopener" });
  return h("section", "card-share", a, h("p", "note", t("share.note")));
}

/** Before a species is chosen: ask for it, and nothing else. */
export function renderChooseSpecies(root) {
  root.replaceChildren(
    h("header", "card-head band-none", h("div", "punch"),
      h("div", "card-id", h("p", "card-name", t("card.chooseSpecies")))),
    h("section", null, h("p", "note", t("card.chooseSpeciesNote"))));
}

/** Publish the listing to the donor side of the demo, and say what the checks found (main.js). */
function publishBlock({ status, edited, name, href, reason, max, canActAsOther, asOther, verified, on }) {
  const button = (key, action, cls = "publish-button") => Object.assign(h("button", cls, t(key)), { type: "button", onclick: action });
  const link = (key, url) => Object.assign(h("a", "publish-link", t(key)), { href: url });
  const body = {
    new: () => [button("pub.button", on.publish), h("p", "note", t("pub.note"))],
    checking: () => [h("p", "publish-live", t("pub.checking"))],
    live: () => [h("p", "publish-live", t("pub.live"), " ", link("pub.view", href)), h("p", "note", t("pub.note"))],
    changed: () => [h("p", "publish-live", t("pub.live"), " ", link("pub.view", href)), button("pub.update", on.publish)],
    repost: () => [h("p", "publish-ask", t("pub.repost", { name })), button("pub.samePet", on.samePet), h("p", "note", t("pub.samePetNote")),
      button("pub.otherPet", on.otherPet, "link")],
    held: () => [h("p", "publish-ask", t(`pub.held.${reason}`, { name, max })), link("pub.seeReview", href), edited ? button("pub.update", on.publish) : null],
    failed: () => [button("pub.button", on.publish), h("p", "error", t("pub.failed"))],
  }[status]();
  const other = Object.assign(h("input"), { type: "checkbox", checked: asOther, onchange: (e) => on.asOther(e.target.checked) });
  return h("div", "publish", ...body,
    (status === "live" || status === "changed") && !verified ? h("p", "note", t("pub.unverified")) : null,
    canActAsOther && status !== "checking" ? h("label", "publish-other", other, h("span", null, t("pub.asOther"))) : null);
}

export function renderCard(root, { listing: l, labels, pred, need, goal30, goal90, helps, cover, best, publish }) {
  const w = waitSummary(pred);
  const stateObj = labels.states.find((s) => s.id === l.State);
  const name = listingName(l);

  const head = h("header", `card-head band-${w.band}`,
    h("div", "punch"),
    cover ? h("img", "card-photo") : null,
    h("div", "card-id",
      h("p", "card-name", name),
      h("p", "card-sub", [speciesLabel(l), t("age.short", { m: l.Age }), breedName(labels, l),
        stateObj ? stateName(stateObj) : ""].filter(Boolean).join(t("list.sep"))),
      need.eligible ? h("p", "card-flag", t("card.inFeed")) : null));
  if (cover) Object.assign(head.querySelector(".card-photo"), { src: cover.url, alt: "" });

  const wait = h("section", "card-wait",
    h("h3", null, t("wait.title")),
    h("p", "wait-headline", w.short),
    h("p", "wait-line", `${w.line} ${t("wait.stillWaiting", { pct: pct(pred.pLongStay) })}`.trim()),
    h("p", "wait-note", t("wait.similarNote")),
    waitBar(pred.proba));

  const top = helps.slice(0, 4);
  const help = h("section", "card-help",
    h("h3", null, t("help.title")),
    top.length
      ? [h("ul", null, top.map((x) =>
          h("li", null, h("span", null, x.text),
            h("span", "delta", t("help.delta", { pp: Math.abs(Math.round(x.pp)) }))))),
        h("p", "note", t("help.note", { ranges: top.map((x) =>
          t("help.range", { lo: Math.round(Math.abs(x.hi)), hi: Math.round(Math.abs(x.lo)) })).join("; ") }))]
      : h("p", "note", t("help.none")));

  const sponsor = h("section", "card-sponsor",
    h("h3", null, t("sponsor.title")),
    need.eligible
      ? [h("p", "sponsor-line", t("sponsor.need", { pct: need.percentile })),
        h("p", "note", t("sponsor.needNote")),
        publish ? publishBlock(publish) : null]
      : [h("p", "sponsor-line", t("sponsor.notYet", { photos: need.morePhotos, words: need.moreWords })),
        h("p", "note", t("sponsor.bar"))]);

  const tips = [];
  if (!l.Description.trim()) tips.push(t("tips.describe"));
  if (best) tips.push(t("tips.betterCover", { best: Math.round(best.appeal), cover: Math.round(cover?.appeal ?? 0) }));
  for (const tip of cover?.hasPet ? cover.tips ?? [] : []) tips.push(t("tips.cover", { text: t(`tip.${tip.stat}`) }));
  const tipBlock = tips.length
    ? h("section", "card-tips", h("h3", null, t("tips.title")), h("ul", null, tips.map((x) => h("li", null, x))))
    : null;

  const share = shareBlock({ l, labels, pred, goal30, name });

  // Animate the wait bar from what is on screen now to the new prediction.
  const prev = [...root.querySelectorAll(".wait-bar span")].map((e) => getComputedStyle(e).flexGrow);
  root.replaceChildren(...[head, wait, sponsor, goalBlock(goal30, goal90, l), share, help, tipBlock].filter(Boolean));
  if (prev.length === 5) {
    const segs = [...root.querySelectorAll(".wait-bar span")];
    const next = segs.map((e) => e.style.flexGrow);
    segs.forEach((e, k) => { e.style.flexGrow = prev[k]; });
    root.offsetWidth; // commit the old widths before transitioning
    segs.forEach((e, k) => { e.style.flexGrow = next[k]; });
  }
}
