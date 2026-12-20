"""Size a monthly "sponsor until adopted" payment by the expected wait, and test it.

  monthly amount = expected care cost over the next 90 days / expected number of payments
  expected payments = 1 + S(30) + S(60)   (paid on day 0, then every 30 days while the pet waits)

S is the model's chance that the pet is still waiting. A pet that waits long spreads its
one-off vet items over more payments, so its monthly amount is lower; a pet that is likely
to go home soon has fewer payments to cover the same items. Beyond day 90 the plan is not
tested: the data says nothing about when those pets are adopted.

The test uses out-of-fold calibrated predictions for all 14,993 listings. Each pet's adoption
day is drawn inside its TRUE class (as in cost_model.coverage_study), then we add up what the
plan would have collected and what the care would have cost.
  coverage = collected / cost   (1.0 = the plan pays for the care)

Compared with plans that don't use the model:
  same wait for all   the class mix of all listings instead of each pet's prediction
  first month's cost  charge the 30-day goal every month (vet items billed again and again)

Writes reports/monthly_plan.json (group totals only, no per-listing values).
Run: uv run python ml/monthly_plan.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from cost_model import PRICES, daily_cost, funding_goal, one_off_cost, survival_rows
from cv import ARTIFACTS
from features import REPORTS, load_train

PAYMENT_DAYS = np.array([0.0, 30.0, 60.0])
HORIZON = 90.0


def expected_payments(p: np.ndarray, waited: np.ndarray) -> np.ndarray:
    T = waited[:, None] + PAYMENT_DAYS[None, :]
    return survival_rows(p, T).sum(axis=1) / np.maximum(survival_rows(p, waited[:, None])[:, 0], 1e-9)


def monthly_amount(df: pd.DataFrame, p: np.ndarray, waited=0.0, carer: str | None = None) -> np.ndarray:
    waited = np.broadcast_to(np.asarray(waited, dtype=float), (len(df),)).copy()
    return funding_goal(df, p, waited, HORIZON, carer=carer).goal.to_numpy() / expected_payments(p, waited)


def draw_days(y: np.ndarray, rng) -> np.ndarray:
    lo = np.array([0, 1, 8, 31, 91.0])[y]
    hi = np.array([1, 8, 31, 91, 91.0])[y]
    return np.where(y == 4, np.inf, rng.uniform(lo, hi))


def realised(df: pd.DataFrame, y: np.ndarray, amounts: dict[str, np.ndarray], rng, carer: str | None = None) -> tuple[dict, np.ndarray, np.ndarray]:
    """Collected per plan, the cost of care and the payments made, for one draw of adoption days (pets listed today)."""
    T = draw_days(y, rng)
    n_paid = (T[:, None] > PAYMENT_DAYS[None, :]).sum(axis=1)
    # One-off items as they really fall: sterilisation only if the pet is still in care by then.
    certain = np.zeros((len(df), 5)); certain[:, 4] = 1.0  # "stays all 90 days" -> items at full price
    items = one_off_cost(df, certain, np.zeros(len(df)), HORIZON, PRICES["carers"][carer]["tier"] if carer else "shelter")
    when = np.maximum(6 - df.Age.to_numpy(), 0) * 30.4
    ster = items.sterilisation.to_numpy() * (T > when)
    cost = daily_cost(df, carer=carer) * np.minimum(T, HORIZON) + items.drop(columns="sterilisation").sum(axis=1).to_numpy() + ster
    return {k: a * n_paid for k, a in amounts.items()}, cost, n_paid


def main(n_draws: int = 50) -> None:
    df = load_train()
    oof = pd.read_csv(ARTIFACTS / "oof_cal_vector_seg_text.csv").set_index("PetID").loc[df.PetID]
    P, y = oof[[f"p{k}" for k in range(5)]].to_numpy(), df.AdoptionSpeed.to_numpy()
    mix = np.tile(np.bincount(y, minlength=5) / len(y), (len(y), 1))
    zero = np.zeros(len(df))
    plans = {"sized by predicted wait": monthly_amount(df, P),
             "same wait for all": monthly_amount(df, mix),
             "first month's cost": funding_goal(df, P, 0.0, 30.0).goal.to_numpy()}
    groups = {"all listings": np.ones(len(df), bool),
              "dogs": df.Type.to_numpy() == 1, "cats": df.Type.to_numpy() == 2,
              "age 0-5 months": df.Age.to_numpy() < 6, "age 6-23 months": df.Age.between(6, 23).to_numpy(),
              "age 2 years or more": df.Age.to_numpy() >= 24}
    earlier = pd.read_csv(ARTIFACTS / "oof_need.csv").set_index("PetID").loc[df.PetID].earlier.to_numpy()
    groups["rescuer's first listing"], groups["rescuer with 30+ earlier listings"] = earlier == 0, earlier >= 30
    q = pd.qcut(P[:, 4], 5, labels=False)
    for k, name in enumerate(["shortest predicted waits (fifth)", "2nd fifth", "3rd fifth", "4th fifth",
                              "longest predicted waits (fifth)"]):
        groups[name] = q == k
    tot = {g: {k: 0.0 for k in (*plans, "cost")} for g in groups}
    rng = np.random.default_rng(0)
    made = 0.0
    for _ in range(n_draws):
        got, cost, n_paid = realised(df, y, plans, rng)
        made += n_paid.mean() / n_draws
        for g, m in groups.items():
            tot[g]["cost"] += cost[m].sum()
            for k in plans:
                tot[g][k] += got[k][m].sum()
    coverage = {g: {"listings": int(groups[g].sum()), **{k: round(v[k] / v["cost"], 3) for k in plans}} for g, v in tot.items()}
    # The same test with an individual rescuer's prices (retail food, private clinics).
    home, got_sum, cost_sum = monthly_amount(df, P, carer="individual"), 0.0, 0.0
    for _ in range(n_draws):
        got, cost, _n = realised(df, y, {"home": home}, rng, "individual")
        got_sum, cost_sum = got_sum + got["home"].sum(), cost_sum + cost.sum()
    out = {"plan": "90-day expected cost / expected payments (day 0, 30, 60 while still waiting)",
           "data": "out-of-fold calibrated predictions, pets listed today, adoption day drawn inside the true class",
           "draws": n_draws, "coverage_individual_rescuer_prices": round(got_sum / cost_sum, 3),
           "monthly_rm_single_pets_individual_median": round(float(np.median(home[df.Quantity == 1])), 1), "coverage": coverage,
           "monthly_rm_single_pets": {f"p{int(100 * z)}": round(float(np.quantile(plans["sized by predicted wait"][df.Quantity == 1], z)), 1)
                                      for z in (0.1, 0.25, 0.5, 0.75, 0.9)},
           "mean_payments_first_90_days": {"predicted": round(float(expected_payments(P, zero).mean()), 3), "observed": round(float(made), 3)}}
    (REPORTS / "monthly_plan.json").write_text(json.dumps(out, indent=1))
    print(pd.DataFrame(coverage).T.to_string())
    print(out["monthly_rm_single_pets"], out["mean_payments_first_90_days"])


if __name__ == "__main__":
    main()
