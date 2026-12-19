// The donor's own demo history, kept on this device only (localStorage): sandbox gifts,
// monthly sponsorships, updates, which pets they opened (counts toward "least seen" in the
// feed), their filters, and the demo clock (days skipped ahead).
const KEY = "lss-donor-v1";
const DAY = 864e5;
const blank = () => ({
  gifts: [], views: {}, filters: { species: "all", state: "all" },
  clock: 0, epoch: null, plans: [], updates: [], seen: 0, // seen = updates already shown on My sponsorships
  pays: [], // real times and amounts of recent payments, for the limits (kept when history is cleared)
  pets: {}, // petId -> { since, done: [vet items], pot, verified, adopted: day | undefined }, only for pets this donor follows
});

let data = (() => {
  try { return { ...blank(), ...JSON.parse(localStorage.getItem(KEY) ?? "{}") }; } catch { return blank(); }
})();
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(data)); } catch { /* private mode */ } };
const id = () => Math.random().toString(36).slice(2, 10);

// ------------------------------------------------------------------ demo clock
/** Days skipped ahead in the demo. */
export const clock = () => data.clock;
export function setClock(day) { data.clock = day; save(); }
/** A demo day (default: today) as a date in ms. Day 0 is the day of the first gift, so the
 *  story moves only with "Skip 30 days", not between real visits. */
export const nowMs = (day = data.clock) => (data.epoch ?? Date.now()) + day * DAY;
export const daysSince = (at) => Math.max(Math.floor((nowMs() - at) / DAY + 1e-6), 0);

// ------------------------------------------------------------------ gifts and pets
export const gifts = () => data.gifts;
export const giftsFor = (petId) => data.gifts.filter((g) => g.petId === petId);
export function addGift(g, day = data.clock) {
  follow(g.petId, day);
  data.gifts.push({ ...g, at: nowMs(day) });
  save();
}
export function follow(petId, day = data.clock) { data.epoch ??= Date.now(); data.pets[petId] ??= { since: day, done: [] }; }
export const followed = () => Object.keys(data.pets);
export const petState = (petId) => data.pets[petId] ?? null;
export function markVet(petId, item) { data.pets[petId].done.push(item); save(); }
/** Money set aside for a pet from earlier months (after food, care and vet items). */
export function setPot(petId, amount) { data.pets[petId].pot = amount; save(); }
export function markVerified(petId) { data.pets[petId].verified = true; save(); }
export function markAdopted(petId, day) { data.pets[petId].adopted = day; save(); }

export const payments = () => data.pays;
export function notePayment(amount) {
  data.pays = [...data.pays, { at: Date.now(), amount }].filter((p) => Date.now() - p.at < DAY);
  save();
}

// ------------------------------------------------------------------ monthly sponsorships
export const plans = () => data.plans;
export const activePlans = () => data.plans.filter((p) => p.status === "active");
export function addPlan(plan) {
  const p = { id: id(), status: "active", start: data.clock, next: data.clock, ...plan };
  data.plans.push(p);
  follow(p.petId);
  save();
  return p;
}
export function changePlan(planId, patch) {
  const p = data.plans.find((x) => x.id === planId);
  const before = { ...p };
  Object.assign(p, patch);
  save();
  return () => { Object.assign(p, before); save(); };
}

// ------------------------------------------------------------------ updates
export const updates = () => data.updates;
export function addUpdate(u) { data.updates.push({ id: id(), ...u }); save(); }
export const unread = () => Math.max(data.updates.length - data.seen, 0);
export function markSeen() { if (data.seen !== data.updates.length) { data.seen = data.updates.length; save(); } }

// ------------------------------------------------------------------ views and filters
export const views = (petId) => data.views[petId] ?? 0;
export function addView(petId) { data.views[petId] = views(petId) + 1; save(); }
export const filters = () => data.filters;
export function setFilter(k, v) { data.filters[k] = v; save(); }

/** Clear history; returns a function that restores it (for Undo). */
export function clearHistory() {
  const before = structuredClone(data);
  data = { ...blank(), filters: data.filters, pays: data.pays };
  save();
  return () => { data = before; save(); };
}
