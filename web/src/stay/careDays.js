// Browser port of ml/care_days.py. Class k covers adoption day T in [EDGES[k], EDGES[k+1]);
// class 4 = still waiting at day 100 (treated as staying through any window past day 91).
export const EDGES = [0, 1, 8, 31, 91];

/** P(T > t) for one probability vector p (length 5). */
export function survival(p, t) {
  let s = p[4];
  for (let k = 0; k < 4; k++) {
    const lo = EDGES[k], hi = EDGES[k + 1];
    s += p[k] * Math.min(Math.max((hi - t) / (hi - lo), 0), 1);
  }
  return s;
}

/** Integral of S(t) from a to b. S is piecewise linear with knots at EDGES: integrate exactly. */
function integrate(p, a, b) {
  const knots = [a, ...EDGES.filter((e) => e > a && e < b), b];
  let total = 0;
  for (let i = 0; i < knots.length - 1; i++) {
    const x0 = knots[i], x1 = knots[i + 1];
    total += ((survival(p, x0) + survival(p, x1)) / 2) * (x1 - x0);
  }
  return total;
}

/** Expected care-days within the first `horizon` days of the listing: E[min(T, horizon)]. */
export const careDays = (p, horizon = 90) => integrate(p, 0, horizon);

/** Expected care-days in the next `horizon` days for a pet already listed `waited` days. */
export function remainingDays(p, waited, horizon = 30) {
  return integrate(p, waited, waited + horizon) / Math.max(survival(p, waited), 1e-9);
}

/** Day by which share q of similar pets is adopted (searched through day 91); Infinity if later. */
export function quantileDay(p, q) {
  for (let t = 0; t <= 91; t += 0.25) if (survival(p, t) <= 1 - q) return t;
  return Infinity;
}

/**
 * Median *remaining* wait for a pet still waiting after `waited` days: the first t with
 * S(t) <= S(waited) / 2, minus waited. Infinity if that is past day 91 (likely 100+ days).
 */
export function remainingMedian(p, waited) {
  const half = survival(p, waited) / 2;
  for (let t = waited; t <= 91; t += 0.25) if (survival(p, t) <= half) return t - waited;
  return Infinity;
}
