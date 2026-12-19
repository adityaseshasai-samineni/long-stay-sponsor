// Limits that stop stolen cards being tested and reports being used to harass rescuers.
// The demo counts on this device. At launch the same rules run on PetFinder.my's server and
// at the payment gateway, per account, card and network address: a browser check alone can
// be bypassed.
export const REVIEW_GOAL = 2000; // RM for 30 days; above this a person looks first (about 1 listing in 70 at most)
const MINUTE = 6e4, DAY = 864e5;
const PAY = { burst: 5, burstMs: 10 * MINUTE, perDay: 10, rmPerDay: 5000 };
const REPORTS_PER_DAY = 3;

/** @param {{at: number, amount: number}[]} past @returns {null | {reason: "burst", minutes: number} | {reason: "day"}} */
export function paymentLimit(past, amount, now = Date.now()) {
  const day = past.filter((p) => now - p.at < DAY), burst = day.filter((p) => now - p.at < PAY.burstMs);
  if (day.length >= PAY.perDay || day.reduce((a, p) => a + p.amount, amount) > PAY.rmPerDay) return { reason: "day" };
  if (burst.length >= PAY.burst) {
    const first = burst.map((p) => p.at).sort((a, b) => a - b)[burst.length - PAY.burst];
    return { reason: "burst", minutes: Math.ceil((first + PAY.burstMs - now) / MINUTE) };
  }
  return null;
}
export const PAY_LIMITS = PAY;
export const canReport = (past, now = Date.now()) => past.filter((at) => now - at < DAY).length < REPORTS_PER_DAY;
