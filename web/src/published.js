// Listings published from the assistant to the donor feed. Demo: kept on this device only
// (localStorage), so anyone can follow a new pet from the form to a sponsorship.
// The stay prediction and need are stored with the listing, so the donor page still
// doesn't load the models; it recomputes them if the model has changed since.
const KEY = "lss-published-v1";
const read = () => { try { return JSON.parse(localStorage.getItem(KEY) ?? "[]"); } catch { return []; } };
const write = (list) => { localStorage.setItem(KEY, JSON.stringify(list)); };

/** In the shape of a demo_pets.json entry. */
export const published = (modelVersion) => read().map(({ at, model, ...p }) => ({
  ...p, local: true, mine: p.rescuer === "me", demo: { listed_days_ago: Math.max(Math.floor((Date.now() - at) / 864e5), 0), impressions: 0, ledger: [] },
  ...(model === modelVersion ? {} : { pred: null, need: null }),
}));

/** Add or update a listing; returns its id. Throws if the browser refuses to store it. */
export function publish({ id, listing, pred, need, cover, model, signatures, rescuer }) {
  const list = read();
  const old = list.find((p) => p.PetID === id);
  const entry = { ...listing, PetID: id ?? `my-${Date.now().toString(36)}`, pred, need, cover, model, signatures, rescuer,
    verified: old?.verified ?? false, at: old?.at ?? Date.now() };
  const rest = list.filter((p) => p !== old);
  try { write([...rest, entry]); } catch { write([...rest, { ...entry, cover: null }]); } // storage full: keep the listing, drop the photo
  return entry.PetID;
}

/** Remove a listing; returns a function that puts it back (for Undo). */
export function unpublish(id) {
  const before = read();
  write(before.filter((p) => p.PetID !== id));
  return () => write(before);
}
/** The (simulated) identity check passed. */
export const verify = (id) => write(read().map((p) => (p.PetID === id ? { ...p, verified: true } : p)));
export const isPublished = (id) => read().some((p) => p.PetID === id);

/** A small JPEG of the cover photo for the feed (at most 640 px wide). */
export async function thumbnail(file) {
  const img = await createImageBitmap(file);
  const k = Math.min(640 / img.width, 1);
  const c = Object.assign(document.createElement("canvas"), { width: Math.round(img.width * k), height: Math.round(img.height * k) });
  c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
  img.close();
  return c.toDataURL("image/jpeg", 0.8);
}
