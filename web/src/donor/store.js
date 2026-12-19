// The donor's own demo history, kept on this device only (localStorage): sandbox gifts,
// which pets they opened (counts toward "least seen" in the feed), and their filters.
const KEY = "lss-donor-v1";
const blank = () => ({ gifts: [], views: {}, filters: { species: "all", state: "all" } });

let data = (() => {
  try { return { ...blank(), ...JSON.parse(localStorage.getItem(KEY) ?? "{}") }; } catch { return blank(); }
})();
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(data)); } catch { /* private mode */ } };

export const gifts = () => data.gifts;
export const giftsFor = (petId) => data.gifts.filter((g) => g.petId === petId);
export function addGift(g) { data.gifts.push({ ...g, at: Date.now() }); save(); }
export const views = (petId) => data.views[petId] ?? 0;
export function addView(petId) { data.views[petId] = views(petId) + 1; save(); }
export const filters = () => data.filters;
export function setFilter(k, v) { data.filters[k] = v; save(); }

/** Clear history; returns a function that restores it (for Undo). */
export function clearHistory() {
  const before = structuredClone(data);
  data = { ...blank(), filters: data.filters };
  save();
  return () => { data = before; save(); };
}
