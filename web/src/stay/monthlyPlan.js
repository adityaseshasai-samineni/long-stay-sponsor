// Browser port of ml/monthly_plan.py: a monthly "sponsor until adopted" payment sized by
// the pet's expected wait.
//   full = expected care cost over the next 90 days / expected number of payments
// (paid today, then every 30 days while the pet waits). On held-out predictions the full
// amount collects 99.9% of the cost of care (reports/monthly_plan.json).
import { survival } from "./careDays.js";
import { fundingGoal } from "./costModel.js";

export const PERIOD = 30;
const LAST_KNOWN_DAY = 91; // the data has no adoption dates past this day

export function monthlyPlan(listing, p, waited, config) {
  const s0 = Math.max(survival(p, waited), 1e-9);
  const still = [1, 2].map((m) => survival(p, waited + m * PERIOD) / s0);
  const payments = 1 + still[0] + still[1];
  const full = fundingGoal(listing, p, { horizon: 3 * PERIOD, waited }, config).goal / payments;
  return {
    full, payments,
    // Chance of still waiting after 1, 2 and 3 months, only where the data can tell.
    checkpoints: [1, 2, 3].filter((m) => waited + m * PERIOD <= LAST_KNOWN_DAY)
      .map((m) => ({ month: m, p: survival(p, waited + m * PERIOD) / s0 })),
    // Amounts people recognise, each with the share of the care it pays for, then the full amount.
    options: [30, full < 150 ? 50 : 100].filter((a) => a < 0.85 * full)
      .map((amount) => ({ amount, share: amount / full }))
      .concat({ amount: Math.max(Math.round(full), 5), share: 1 }),
  };
}
