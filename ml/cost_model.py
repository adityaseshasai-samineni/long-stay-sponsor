"""Cost-of-care model: stay probabilities + listing fields -> funding goal in RM, with a range.

  goal = daily care cost x expected care-days in the window + expected one-off vet items

* Daily care = food (x species/size multiplier) + routine medical, per animal, x Quantity.
* Care-days come from the calibrated stay distribution (ml/care_days.py): for a pet
  already listed `waited` days, X = care-days in the next `horizon` days.
* One-off items (vaccination, deworming, sterilisation, injury treatment) are counted
  only if the listing says they're still needed ("not sure" counts half). Sterilising
  a pet under 6 months counts only if it is still in care when it reaches 6 months,
  inside the window (probability from the survival curve).
* Ranges: a single pet's 80% range comes from the care-day quantiles. A pool's range
  uses a normal approximation to the sum (means and variances add), which is much
  narrower relative to the total than any single pet's range.

All prices and their sources are in ml/cost_prices.json (shared with the browser).
Run as a script to evaluate range coverage on out-of-fold predictions:
  uv run python ml/cost_model.py [oof_file]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from care_days import EDGES, care_days
from cv import ARTIFACTS
from features import REPORTS, load_train

PRICES = json.loads((Path(__file__).parent / "cost_prices.json").read_text())
Z80 = 1.2815515655446004  # two-sided 80% normal interval


def survival_rows(p: np.ndarray, T: np.ndarray) -> np.ndarray:
    """S(t) = P(T > t) with a different set of times per row: p (n, 5), T (n, m) -> (n, m)."""
    S = np.repeat(p[:, [4]], T.shape[1], axis=1)
    for k in range(4):
        lo, hi = EDGES[k], EDGES[k + 1]
        S = S + p[:, [k]] * np.clip((hi - T) / (hi - lo), 0.0, 1.0)
    return S


def _integral(p: np.ndarray, a: np.ndarray, b: np.ndarray, weight_from: np.ndarray | None = None) -> np.ndarray:
    """Row-wise exact integral of S(t), or of 2(t - weight_from) S(t), from a to b.
    S is linear between the class edges, so Simpson's rule on each piece is exact."""
    K = np.sort(np.clip(np.column_stack([a, np.tile(EDGES, (len(a), 1)), b]), a[:, None], b[:, None]), axis=1)
    t0, t1 = K[:, :-1], K[:, 1:]
    tm = (t0 + t1) / 2
    f = lambda T: survival_rows(p, T) if weight_from is None else 2 * (T - weight_from[:, None]) * survival_rows(p, T)
    return ((t1 - t0) / 6 * (f(t0) + 4 * f(tm) + f(t1))).sum(axis=1)


def care_day_stats(p: np.ndarray, waited: np.ndarray, horizon: float) -> dict[str, np.ndarray]:
    """Mean, sd and 10th/90th percentile of X = care-days in (waited, waited + horizon] given still listed."""
    p = np.atleast_2d(p)
    waited = np.asarray(waited, dtype=float)
    end = waited + horizon
    s0 = np.maximum(survival_rows(p, waited[:, None])[:, 0], 1e-9)
    mean = _integral(p, waited, end) / s0
    ex2 = _integral(p, waited, end, weight_from=waited) / s0
    sd = np.sqrt(np.maximum(ex2 - mean ** 2, 0.0))
    grid = np.arange(0.0, horizon + 1e-9, 0.25)
    cond = survival_rows(p, waited[:, None] + grid[None, :]) / s0[:, None]  # P(X > x)
    q = {}
    for name, level in (("p10", 0.10), ("p90", 0.90)):
        hit = cond <= 1 - level
        q[name] = np.where(hit.any(axis=1), grid[hit.argmax(axis=1)], horizon)
    return {"mean": mean, "sd": sd, **q}


def daily_cost(df: pd.DataFrame, level: str = "central", overhead: bool = False, carer: str | None = None) -> np.ndarray:
    dc = PRICES["daily_care"]
    mult = PRICES["food_multiplier"]
    species = np.where(df.Type.to_numpy() == 2, "cat", "dog")
    size = df.MaturitySize.clip(1, 4).astype(int).astype(str).to_numpy()
    m = np.array([mult[s][z] for s, z in zip(species, size)])
    food = PRICES["carers"][carer]["food"] if carer else dc["food"][level]
    per_animal = food * m + dc["routine_medical"][level]
    if overhead:
        per_animal = per_animal + dc["overhead_optional"][level]
    return per_animal * df.Quantity.clip(lower=1).to_numpy()


def one_off_cost(df: pd.DataFrame, p: np.ndarray, waited: np.ndarray, horizon: float,
                 tier: str = "shelter") -> pd.DataFrame:
    """Expected one-off vet costs inside the window, per item (RM)."""
    oo, t = PRICES["one_off"], PRICES["one_off"][tier]
    half = oo["unsure_weight"]
    need = lambda col: np.select([df[col] == 2, df[col] == 3], [1.0, half], 0.0)  # 1 yes, 2 no, 3 not sure
    cat = df.Type.to_numpy() == 2
    qty = df.Quantity.clip(lower=1).to_numpy()
    doses = np.where(cat, oo["vaccination_doses"]["cat"], oo["vaccination_doses"]["dog"])
    vacc = need("Vaccinated") * doses * t["vaccination_per_dose"]["value"]
    deworm = need("Dewormed") * t["deworming"]["value"]
    # Sterilisation: at 6 months; for younger pets only if still in care then, inside the window.
    ster_price = np.where(cat, t["sterilisation"]["cat"], t["sterilisation"]["dog"])
    days_to_6m = np.maximum(oo["sterilise_from_age_months"] - df.Age.to_numpy(), 0) * PRICES["days_per_month"]
    when = np.maximum(days_to_6m, waited)  # sterilised no earlier than now
    s_now = np.maximum(survival_rows(p, waited[:, None])[:, 0], 1e-9)
    reach = np.where(when <= waited + horizon, survival_rows(p, when[:, None])[:, 0] / s_now, 0.0)
    ster = need("Sterilized") * ster_price * reach
    injury = np.select([df.Health == 2, df.Health == 3],
                       [t["minor_injury"]["value"], t["serious_injury"]["value"]], 0.0)
    out = pd.DataFrame({"vaccination": vacc, "deworming": deworm, "sterilisation": ster,
                        "injury_treatment": injury}, index=df.index)
    return out.mul(qty, axis=0)


def funding_goal(df: pd.DataFrame, p: np.ndarray, waited=0.0, horizon: float = 30.0,
                 tier: str = "shelter", level: str = "central", overhead: bool = False,
                 carer: str | None = None) -> pd.DataFrame:
    """Per-listing goal for the next `horizon` days. Columns are in RM unless named *_days.
    carer "shelter" or "individual" picks that preset's food price and clinic tier."""
    tier = PRICES["carers"][carer]["tier"] if carer else tier
    waited = np.broadcast_to(np.asarray(waited, dtype=float), (len(df),)).copy()
    stats = care_day_stats(p, waited, horizon)
    daily = daily_cost(df, level, overhead, carer)
    one = one_off_cost(df, p, waited, horizon, tier)
    one_total = one.sum(axis=1).to_numpy()
    return pd.DataFrame({
        "care_days": stats["mean"], "care_days_sd": stats["sd"],
        "care_days_p10": stats["p10"], "care_days_p90": stats["p90"],
        "daily_cost": daily, "care_cost": daily * stats["mean"], "one_off": one_total,
        "goal": daily * stats["mean"] + one_total,
        "goal_p10": daily * stats["p10"] + one_total, "goal_p90": daily * stats["p90"] + one_total,
        "goal_sd": daily * stats["sd"],
        **{f"one_off_{k}": v for k, v in one.items()},
    }, index=df.index)


RHO_BUCKETS = [2, 10, 30, 100]  # rescuer size buckets: 2-9, 10-29, 30-99, 100+ listings


def size_bucket(n_listings) -> np.ndarray:
    return np.searchsorted(RHO_BUCKETS, np.asarray(n_listings), side="right") - 1  # -1 = single listing


def pooled_sd(sd: np.ndarray, groups: np.ndarray | None = None, rho=0.0) -> float:
    """SD of a sum of pets. Pets from the same rescuer/shelter share an error component
    (week 3 finding): Var = sum sd_i^2 + rho_g * sum over same-group pairs i != j of sd_i sd_j.
    rho is a scalar or a per-pet array (the value for that pet's group)."""
    var = float((sd ** 2).sum())
    if groups is None:
        return float(np.sqrt(var))
    rho = np.broadcast_to(np.asarray(rho, dtype=float), sd.shape)
    for g in np.unique(groups):
        m = groups == g
        sg = sd[m]
        var += rho[m][0] * (sg.sum() ** 2 - (sg ** 2).sum())
    return float(np.sqrt(var))


def pooled_goal(goals: pd.DataFrame, groups: np.ndarray | None = None, rho=0.0) -> dict[str, float]:
    """Sum of pets' goals with an 80% normal interval; pass rescuer/shelter ids as groups."""
    mean = float(goals.goal.sum())
    sd = pooled_sd(goals.goal_sd.to_numpy(), groups, rho)
    return {"goal": mean, "low": max(mean - Z80 * sd, 0.0), "high": mean + Z80 * sd,
            "half_width_pct": 100 * Z80 * sd / mean if mean else 0.0}


def rho_by_size(resid_std: np.ndarray, rescuer: np.ndarray) -> list[float]:
    """Within-rescuer correlation of standardised residuals, per rescuer-size bucket.
    Each rescuer counts equally inside its bucket (big shelters would otherwise dominate)."""
    g = pd.Series(resid_std).groupby(rescuer)
    n = g.size()
    per = (g.sum() ** 2 - g.apply(lambda v: (v ** 2).sum())) / (n * (n - 1)).where(n > 1)
    b = size_bucket(n.values)
    return [round(float(np.clip(per[b == k].mean(), 0.0, 1.0)), 4) for k in range(len(RHO_BUCKETS))]


# ----------------------------------------------------------------- evaluation
def _observed_days(y: np.ndarray, horizon: float, rng) -> np.ndarray:
    """Simulated observed care-days in the first `horizon` days: adoption day drawn evenly
    within the true class (the same assumption the model uses), class 4 stays all window."""
    lo = np.array([0, 1, 8, 31, 91.0])[y]
    hi = np.array([1, 8, 31, 91, 1e9])[y]
    t = np.where(y == 4, np.inf, rng.uniform(lo, np.minimum(hi, 91.0)))
    return np.minimum(t, horizon)


def coverage_study(P: np.ndarray, y: np.ndarray, rescuer: np.ndarray, horizon: float = 90.0,
                   n_pools: int = 3000, seed: int = 0) -> list[dict]:
    """How often does the predicted 80% range contain the observed care-days total?"""
    rng = np.random.default_rng(seed)
    st = care_day_stats(P, np.zeros(len(P)), horizon)
    # Rescuer correlation, cross-fitted: estimated on one half of the rescuers, used on the other.
    obs_mid = care_days(np.eye(5), horizon)[y]
    r = (obs_mid - st["mean"]) / np.maximum(st["sd"], 1e-6)
    ids = pd.unique(rescuer)
    half = set(rng.permutation(ids)[: len(ids) // 2])
    in_a = np.array([g in half for g in rescuer])
    rho_a, rho_b = rho_by_size(r[in_a], rescuer[in_a]), rho_by_size(r[~in_a], rescuer[~in_a])
    n_resc = pd.Series(rescuer).map(pd.Series(rescuer).value_counts()).to_numpy()
    bucket = np.maximum(size_bucket(n_resc), 0)
    # each pet gets the correlation estimated on the other half of the rescuers
    rho_for = np.where(in_a, np.array(rho_b)[bucket], np.array(rho_a)[bucket])
    rows = []
    by_rescuer = pd.Series(np.arange(len(y))).groupby(rescuer).apply(np.array)
    for design in ("random", "same_rescuer", "same_rescuer_rho"):
        for n in (1, 5, 10, 30):
            if design.startswith("same_rescuer"):
                eligible = [ix for ix in by_rescuer if len(ix) >= n]
                if n == 1 or len(eligible) < 20:
                    continue
            hits, widths = [], []
            for _ in range(n_pools):
                if design == "random":
                    ix = rng.choice(len(y), n, replace=False)
                else:
                    pool = eligible[rng.integers(len(eligible))]
                    ix = rng.choice(pool, n, replace=False)
                obs = _observed_days(y[ix], horizon, rng).sum()
                if n == 1:
                    lo, hi, mean = st["p10"][ix[0]], st["p90"][ix[0]], st["mean"][ix[0]]
                else:
                    mean = st["mean"][ix].sum()
                    rho = rho_for[ix[0]] if design == "same_rescuer_rho" else 0.0
                    sd = pooled_sd(st["sd"][ix], np.zeros(n) if rho else None, rho)
                    lo, hi = mean - Z80 * sd, mean + Z80 * sd
                hits.append(lo <= obs <= hi)
                widths.append((hi - lo) / 2 / mean * 100)
            rows.append({"design": design, "pool_size": n, "coverage_pct": round(100 * np.mean(hits), 1),
                         "half_width_pct_of_mean": round(float(np.median(widths)), 1),
                         "eligible_rescuers": len(eligible) if design.startswith("same_rescuer") else None})
    return rows, {"size_buckets_from": RHO_BUCKETS, "rho_half_a": rho_a, "rho_half_b": rho_b,
                  "rho_all": rho_by_size(r, rescuer)}


PARITY_CASES = [  # (name, kwargs) checked by web/scripts/parity.mjs
    ("next30", dict(waited=0.0, horizon=30.0)),
    ("waited45_next30", dict(waited=45.0, horizon=30.0)),
    ("first90_private_high_overhead", dict(waited=0.0, horizon=90.0, tier="private", level="high", overhead=True)),
    ("next30_individual", dict(waited=0.0, horizon=30.0, carer="individual")),
]


def export_config(rho: list[float], path: Path) -> None:
    """Prices (with sources) + rescuer correlation table, for the browser."""
    cfg = {**PRICES, "rescuer_rho": {"size_buckets_from": RHO_BUCKETS, "rho": rho,
                                      "note": "Within-rescuer correlation of care-day errors by rescuer size, "
                                              "estimated on out-of-fold predictions (reports/cost_model.json)."}}
    path.write_text(json.dumps(cfg, indent=1))


def write_parity_fixture(df: pd.DataFrame, P: np.ndarray, rho: list[float], path: Path) -> None:
    cols = ["goal", "goal_p10", "goal_p90", "goal_sd", "care_days", "one_off", "daily_cost"]
    out = {name: funding_goal(df, P, **kw)[cols].to_numpy().tolist() for name, kw in PARITY_CASES}
    out["columns"] = cols
    # Pooled goals for the 5 largest rescuers (next 30 days), using their listing counts.
    g = funding_goal(df, P, waited=0.0, horizon=30.0)
    sizes = df.RescuerID.value_counts()
    pools = []
    for rid in sizes.index[:5]:
        m = (df.RescuerID == rid).to_numpy()
        rho_g = rho[max(int(size_bucket(sizes[rid])), 0)]
        pools.append({"rescuer": rid, "size": int(sizes[rid]), "rows": np.nonzero(m)[0].tolist(),
                      **pooled_goal(g[m], np.zeros(m.sum()), rho_g)})
    out["pools"] = pools
    path.write_text(json.dumps(out))


def main(oof_file: str = "oof_cal_vector_seg.csv") -> None:
    df = load_train()
    oof = pd.read_csv(ARTIFACTS / oof_file)
    assert (oof.PetID.values == df.PetID.values).all()
    P = oof[[f"p{k}" for k in range(5)]].to_numpy()
    y = oof.y.to_numpy()

    cov, rho = coverage_study(P, y, df.RescuerID.to_numpy())
    print(pd.DataFrame(cov).to_string(index=False))
    print("rescuer correlation:", rho)

    g30 = funding_goal(df, P, 0.0, 30.0)
    g90 = funding_goal(df, P, 0.0, 90.0)
    summary = {
        "oof_file": oof_file,
        "coverage_80pct_intervals": cov,
        "rescuer_correlation": rho,
        "per_listing_30d": g30[["goal", "goal_p10", "goal_p90", "care_cost", "one_off", "daily_cost"]]
                           .describe(percentiles=[.1, .5, .9]).round(1).to_dict(),
        "per_listing_90d": g90[["goal", "goal_p10", "goal_p90"]].describe(percentiles=[.1, .5, .9]).round(1).to_dict(),
        "one_off_share_of_goal_90d_pct": round(float(g90.one_off.sum() / g90.goal.sum() * 100), 1),
        "price_sensitivity_90d_total_rm": {
            lvl: round(float(funding_goal(df, P, 0.0, 90.0, level=lvl).goal.sum()))
            for lvl in ("low", "central", "high")},
        "tier_sensitivity_90d_total_rm": {
            tier: round(float(funding_goal(df, P, 0.0, 90.0, tier=tier).goal.sum()))
            for tier in ("shelter", "private")},
        "carer_30d": {
            c: {f"p{int(100 * z)}": round(float(v)) for z in (.1, .5, .9, .99)
                for v in [funding_goal(df, P, 0.0, 30.0, carer=c).goal.quantile(z)]}
            for c in ("shelter", "individual")},
    }
    (REPORTS / "cost_model.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("coverage_80pct_intervals",)}, indent=1)[:3000])


if __name__ == "__main__":
    main(*sys.argv[1:])
