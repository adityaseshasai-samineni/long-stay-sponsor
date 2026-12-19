// The queue of listings waiting for a person at PetFinder.my. Demo: kept on this device,
// with a page (#/review) where you can play the reviewer.
//   copy | text | goal   found by the checks before publishing: not in the feed until approved
//   report               sent by a visitor: stays visible, but payouts are held until checked
//                        (one false report must not be enough to hide someone's pet)
const KEY = "lss-review-v1";
const read = () => { try { return JSON.parse(localStorage.getItem(KEY) ?? "[]"); } catch { return []; } };
const write = (list) => { try { localStorage.setItem(KEY, JSON.stringify(list)); } catch { /* private mode */ } };

export const reviews = () => read();
export const openReviews = () => read().filter((r) => r.status === "open");
export function addReview(r) {
  write([...read(), { id: Math.random().toString(36).slice(2, 10), at: Date.now(), status: "open", ...r }]);
}
/** @param {"fine"|"removed"} status */
export function decide(petId, status) {
  write(read().map((r) => (r.petId === petId && r.status === "open" ? { ...r, status } : r)));
}
/** Empty the queue (demo reset). */
export const clearReviews = () => write([]);
/** Forget a listing's reviews (it was taken down, or is being checked again). */
export const forget = (petId) => write(read().filter((r) => r.petId !== petId));

/** null | "reported" (payouts held) | "held" (not in the feed) | "removed" */
export function reviewState(petId, list = read()) {
  const mine = list.filter((r) => r.petId === petId);
  if (mine.some((r) => r.status === "removed")) return "removed";
  const open = mine.filter((r) => r.status === "open");
  return open.some((r) => r.kind !== "report") ? "held" : open.length ? "reported" : null;
}
export const reportTimes = () => read().filter((r) => r.kind === "report").map((r) => r.at);
