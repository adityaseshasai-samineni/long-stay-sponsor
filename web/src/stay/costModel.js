// Browser port of ml/cost_model.py: funding goal (RM) for one listing, and pooled goals.
// `config` is web/public/models/cost_config.json (prices with sources + rescuer correlation).
import { EDGES, survival } from "./careDays.js";

export const Z80 = 1.2815515655446004;

// Exact integral of S(t) (or 2(t - from) S(t)) over [a, b]: S is linear between EDGES.
function integral(p, a, b, from = null) {
  const knots = [a, ...EDGES.filter((e) => e > a && e < b), b];
  const f = (t) => (from === null ? survival(p, t) : 2 * (t - from) * survival(p, t));
  let total = 0;
  for (let i = 0; i < knots.length - 1; i++) {
    const t0 = knots[i], t1 = knots[i + 1];
    total += ((t1 - t0) / 6) * (f(t0) + 4 * f((t0 + t1) / 2) + f(t1));
  }
  return total;
}

/** Mean, sd, p10, p90 of care-days in (waited, waited + horizon] for a pet still listed. */
export function careDayStats(p, waited, horizon) {
  const s0 = Math.max(survival(p, waited), 1e-9);
  const mean = integral(p, waited, waited + horizon) / s0;
  const ex2 = integral(p, waited, waited + horizon, waited) / s0;
  const sd = Math.sqrt(Math.max(ex2 - mean * mean, 0));
  const quantile = (level) => {
    for (let k = 0; k * 0.25 <= horizon + 1e-9; k++) {
      const x = k * 0.25;
      if (survival(p, waited + x) / s0 <= 1 - level) return x;
    }
    return horizon;
  };
  return { mean, sd, p10: quantile(0.1), p90: quantile(0.9) };
}

export function dailyCost(listing, config, level = "central", overhead = false, carer = null) {
  const dc = config.daily_care;
  const species = listing.Type === 2 ? "cat" : "dog";
  const size = String(Math.min(Math.max(listing.MaturitySize, 1), 4));
  const food = carer ? config.carers[carer].food : dc.food[level];
  let perAnimal = food * config.food_multiplier[species][size] + dc.routine_medical[level];
  if (overhead) perAnimal += dc.overhead_optional[level];
  return perAnimal * Math.max(listing.Quantity, 1);
}

export function oneOffCost(listing, p, waited, horizon, config, tier = "shelter") {
  const oo = config.one_off, t = oo[tier];
  const need = (v) => (v === 2 ? 1 : v === 3 ? oo.unsure_weight : 0); // 1 yes, 2 no, 3 not sure
  const cat = listing.Type === 2;
  const qty = Math.max(listing.Quantity, 1);
  const doses = cat ? oo.vaccination_doses.cat : oo.vaccination_doses.dog;
  const vaccination = need(listing.Vaccinated) * doses * t.vaccination_per_dose.value;
  const deworming = need(listing.Dewormed) * t.deworming.value;
  const daysTo6m = Math.max(oo.sterilise_from_age_months - listing.Age, 0) * config.days_per_month;
  const when = Math.max(daysTo6m, waited);
  const reach = when <= waited + horizon ? survival(p, when) / Math.max(survival(p, waited), 1e-9) : 0;
  const sterilisation = need(listing.Sterilized) * (cat ? t.sterilisation.cat : t.sterilisation.dog) * reach;
  const injury_treatment = listing.Health === 2 ? t.minor_injury.value : listing.Health === 3 ? t.serious_injury.value : 0;
  const items = { vaccination, deworming, sterilisation, injury_treatment };
  for (const k of Object.keys(items)) items[k] *= qty;
  return items;
}

/**
 * Goal for the next `horizon` days for a pet listed `waited` days ago. RM unless *_days.
 * listing.carer ("shelter" or "individual") picks that preset's food price and clinic tier.
 */
export function fundingGoal(listing, p, { waited = 0, horizon = 30, tier = "shelter", level = "central", overhead = false, carer = listing.carer ?? null } = {}, config) {
  if (carer) tier = config.carers[carer].tier;
  const st = careDayStats(p, waited, horizon);
  const daily = dailyCost(listing, config, level, overhead, carer);
  const items = oneOffCost(listing, p, waited, horizon, config, tier);
  const oneOff = Object.values(items).reduce((a, b) => a + b, 0);
  return {
    care_days: st.mean, care_days_sd: st.sd, care_days_p10: st.p10, care_days_p90: st.p90,
    daily_cost: daily, care_cost: daily * st.mean, one_off: oneOff, one_off_items: items,
    goal: daily * st.mean + oneOff,
    goal_p10: daily * st.p10 + oneOff, goal_p90: daily * st.p90 + oneOff,
    goal_sd: daily * st.sd,
  };
}

/** Correlation between pets of one rescuer/shelter, by its number of listings. */
export function rescuerRho(nListings, config) {
  const { size_buckets_from: from, rho } = config.rescuer_rho;
  let k = -1;
  for (let i = 0; i < from.length; i++) if (nListings >= from[i]) k = i;
  return k < 0 ? 0 : rho[k];
}

/**
 * Pooled goal with an 80% range. groups[i] = shelter id of goals[i];
 * shelterSizes = { [shelterId]: number of listings } (sets that shelter's correlation).
 */
export function pooledGoal(goals, groups, shelterSizes, config) {
  const mean = goals.reduce((a, g) => a + g.goal, 0);
  let variance = goals.reduce((a, g) => a + g.goal_sd ** 2, 0);
  const byGroup = new Map();
  goals.forEach((g, i) => {
    const k = groups ? groups[i] : i;
    const e = byGroup.get(k) ?? { sum: 0, sq: 0 };
    e.sum += g.goal_sd; e.sq += g.goal_sd ** 2;
    byGroup.set(k, e);
  });
  if (groups) for (const [k, e] of byGroup) variance += rescuerRho(shelterSizes[k] ?? 1, config) * (e.sum ** 2 - e.sq);
  const sd = Math.sqrt(variance);
  return { goal: mean, low: Math.max(mean - Z80 * sd, 0), high: mean + Z80 * sd, half_width_pct: mean ? (100 * Z80 * sd) / mean : 0 };
}
