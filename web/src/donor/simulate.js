// The demo's stand-in for time passing. At launch these events come from PetFinder.my
// (adoption reported, clinic receipt approved, payment collected); here "Skip 30 days"
// plays them out for the pets this donor follows. The other pets in the feed stay as they
// are today. Adoptions are drawn at the model's predicted rate, with a fixed draw per pet
// and month, so the same steps always give the same story.
import { survival } from "../stay/careDays.js";
import { reviewState } from "../safeguards/review.js";
import * as store from "./store.js";

const STEP = 30;
const NOTICE = 7;        // days between telling a sponsor about a move and the next payment
const LATE_MONTHLY = 0.1; // ASSUMPTION, demo only: monthly adoption chance after day 91, where the data is silent
const LAST_KNOWN_DAY = 91;

function draw(key) { // FNV-1a hash -> [0, 1)
  let h = 2166136261;
  for (const c of key) h = Math.imul(h ^ c.codePointAt(0), 16777619);
  h = Math.imul(h ^ (h >>> 15), 2246822507);
  return ((h ^ (h >>> 13)) >>> 0) / 4294967296;
}

export function adoptionChance(proba, waited, days = STEP) {
  const known = Math.min(Math.max(LAST_KNOWN_DAY - waited, 0), days);
  const stay = survival(proba, waited + known) / Math.max(survival(proba, waited), 1e-9);
  return 1 - stay * (1 - LATE_MONTHLY) ** ((days - known) / STEP);
}

/** The next pet for a moved sponsorship: most in need in the same state, else anywhere. */
export function nextPet(ctx, from) {
  const taken = new Set(store.activePlans().map((p) => p.petId));
  const open = ctx.pets.filter((p) => p.PetID !== from.PetID && !p.adopted && store.petState(p.PetID)?.adopted == null && !p.local && !p.review && p.share < 1 && !taken.has(p.PetID))
    .sort((a, b) => b.score - a.score);
  return open.find((p) => p.State === from.State) ?? open[0] ?? null;
}

/** The pet is adopted on `day`: tell the sponsor, pass on what is `left` of the money set
 *  aside, then move or end their monthly sponsorship. */
export function adopt(ctx, pet, day = store.clock(), left = pet.raised) {
  store.follow(pet.PetID, day);
  store.markAdopted(pet.PetID, day);
  const given = store.giftsFor(pet.PetID).reduce((a, g) => a + g.amount, 0);
  const days = pet.waited + Math.max(day - store.clock(), 0);
  store.addUpdate({ kind: "adopted", petId: pet.PetID, day, days, amount: given });
  const heir = nextPet(ctx, pet);
  store.setPot(pet.PetID, 0);
  if (heir && left >= 1) {
    store.follow(heir.PetID, day);
    store.setPot(heir.PetID, (store.petState(heir.PetID).pot ?? 0) + left);
    store.addUpdate({ kind: "surplus", petId: heir.PetID, fromId: pet.PetID, day, amount: left });
  }
  for (const plan of store.activePlans().filter((p) => p.petId === pet.PetID)) {
    const to = plan.onAdopt === "move" ? heir : null;
    if (!to) {
      store.changePlan(plan.id, { status: "ended" });
      store.addUpdate({ kind: "ended", petId: pet.PetID, day });
      continue;
    }
    const next = Math.max(plan.next, day + NOTICE);
    store.changePlan(plan.id, { petId: to.PetID, next });
    store.follow(to.PetID, day);
    store.addUpdate({ kind: "moved", petId: to.PetID, day, amount: plan.amount, next });
  }
}

/** A reviewer removed the listing: end its sponsorships and return what wasn't used. */
export function refund(ctx, pet) {
  const mine = store.giftsFor(pet.PetID).reduce((a, g) => a + g.amount, 0), day = store.clock();
  for (const plan of store.activePlans().filter((p) => p.petId === pet.PetID)) store.changePlan(plan.id, { status: "ended" });
  if (mine) store.addUpdate({ kind: "refunded", petId: pet.PetID, day, amount: Math.min(mine, pet.raised) });
}

function collect(until) {
  for (const plan of store.activePlans()) {
    while (plan.next <= until) {
      const { next: day, amount, petId, who, method } = plan;
      if (reviewState(petId)) { store.changePlan(plan.id, { next: day + STEP }); continue; } // no charge while a listing is being checked
      store.addGift({ petId, amount, who, method, planId: plan.id }, day);
      store.addUpdate({ kind: "paid", petId, day, amount });
      store.changePlan(plan.id, { next: day + STEP });
    }
  }
}

/** Jump 30 days ahead. `refresh` recomputes ctx.pets after state changes. */
export function skipMonth(ctx, refresh) {
  const start = store.clock(), end = start + STEP;
  const pets = store.followed().map((id) => ctx.byId.get(id)).filter((p) => p && !p.adopted && !p.review);
  // While a listing is being checked nothing is paid out, so all its money stays set aside.
  for (const id of store.followed()) { const p = ctx.byId.get(id); if (p?.review && !p.adopted) store.setPot(id, p.raised); }
  const gone = [];
  for (const p of pets) {
    // Vet items are paid on a receipt as soon as the money set aside covers them, most urgent
    // first; then food and routine care. What is left stays set aside for this pet.
    if (!p.verified) { // the demo lets the rescuer pass the identity check; until then the money was held
      store.markVerified(p.PetID);
      store.addUpdate({ kind: "released", petId: p.PetID, day: start + 5 });
    }
    let pot = p.raised;
    const items = p.goal.one_off_items;
    for (const [item, ok] of [["injury_treatment", true], ["vaccination", true], ["deworming", true], ["sterilisation", p.Age >= 6]]) {
      if (!ok || items[item] < 0.5 || items[item] > pot) continue;
      pot -= items[item];
      store.markVet(p.PetID, item);
      store.addUpdate({ kind: "vet", petId: p.PetID, day: start + 9, item, amount: items[item] });
    }
    const chance = adoptionChance(p.pred.proba, p.waited);
    const u = draw(`${p.PetID}/${start}`);
    const day = u < chance ? start + 11 + Math.floor((u / chance) * 18) : null; // adoption day, if any
    store.setPot(p.PetID, Math.max(pot - p.goal.daily_cost * (day === null ? STEP : day - start), 0));
    if (day !== null) gone.push([p, day]);
    else store.addUpdate({ kind: "waiting", petId: p.PetID, day: end - 1, days: p.waited + STEP - 1 });
  }
  // In date order, taking any payment that falls due before each adoption.
  for (const [p, day] of gone.sort((a, b) => a[1] - b[1])) {
    collect(day - 1);
    const recent = store.giftsFor(p.PetID).filter((g) => g.at > store.nowMs(start + 0.5)).reduce((a, g) => a + g.amount, 0);
    adopt(ctx, p, day, store.petState(p.PetID).pot + recent);
  }
  collect(end);
  store.setClock(end);
  refresh();
}
