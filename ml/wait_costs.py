"""What long waits cost, and how much of that money the need ranking can reach.

For every listing we know the adoption-speed class but not the exact day, and nothing after day
100. So care is counted over the first 90 days of a listing only: pets still waiting at day 100
cost at least this much. Days inside a class are averaged (even spread, as elsewhere).
Costs are food and routine medical care; vet items are reported apart, because they are owed
whether or not a pet waits.

Writes reports/wait_costs.json (totals only). Run: uv run python ml/wait_costs.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from cost_model import PRICES, daily_cost, one_off_cost
from cv import ARTIFACTS
from features import LONG_STAY, REPORTS, load_train

LO, HI = np.array([0, 1, 8, 31, 90.0]), np.array([1, 8, 31, 90, 90.0])
GROUPS = {"same day to 7 days": [0, 1], "8 to 30 days": [2], "31 to 90 days": [3], "100+ days": [4]}


def top_share(score: np.ndarray, cost: np.ndarray, share: float) -> float:
    """Share of all care cost that belongs to the `share` of listings ranked first."""
    k = int(round(share * len(score)))
    return float(cost[np.argsort(-score, kind="stable")[:k]].sum() / cost.sum())


def main() -> None:
    df = load_train()
    y, qty = df.AdoptionSpeed.to_numpy(), df.Quantity.clip(lower=1).to_numpy()
    days = ((LO + HI) / 2)[y]
    stays = np.zeros((len(df), 5)); stays[:, 4] = 1.0
    need = pd.read_csv(ARTIFACTS / "oof_need.csv").set_index("PetID").loc[df.PetID]
    oof = pd.read_csv(ARTIFACTS / "oof_cal_vector_seg_text.csv").set_index("PetID").loc[df.PetID]
    out: dict = {"window_days": 90, "note": "care = food and routine medical for the first 90 days; pets still waiting at day 100 cost at least this",
                 "listings": len(df), "carers": {}}
    for carer in ("shelter", "individual"):
        care = daily_cost(df, carer=carer) * days
        vet = one_off_cost(df, stays, np.zeros(len(df)), 90.0, PRICES["carers"][carer]["tier"]).sum(axis=1).to_numpy()
        rows = {}
        for name, ks in GROUPS.items():
            m = np.isin(y, ks)
            rows[name] = {"listings_share": round(float(m.mean()), 3), "care_cost_share": round(float(care[m].sum() / care.sum()), 3),
                          "care_rm_per_pet": round(float(care[m].sum() / qty[m].sum()), 1),
                          "care_rm_per_listing": round(float(care[m].mean()), 1), "vet_rm_per_listing": round(float(vet[m].mean()), 1)}
        fast, slow = rows["same day to 7 days"], rows["100+ days"]
        reach = {f"top {int(100 * s)}%": {
            "need score": round(top_share(need.p_long_need.to_numpy(), care, s), 3),
            "full prediction": round(top_share(oof.p4.to_numpy(), care, s), 3),
            "any order": s, "perfect knowledge": round(top_share(days + 0.0, care, s), 3)} for s in (0.1, 0.2, 0.3)}
        out["carers"][carer] = {"by_wait": rows, "ratio_100plus_to_first_week": round(slow["care_rm_per_pet"] / fast["care_rm_per_pet"], 1),
                                "total_care_rm": round(float(care.sum())), "care_cost_reached_by_ranking_first": reach}
    (REPORTS / "wait_costs.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
