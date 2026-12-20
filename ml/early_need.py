"""Is the model better than simply putting the longest-waiting pets first?

Days waited is free and needs no model, so it is the baseline the feed has to beat. A feed is drawn at
random: every eligible listing was posted 0 to 90 days ago, and pets already adopted by then are gone.
Who among the rest will still be waiting on day 100? (Adoption days are spread evenly inside each true
class, as in care_days.py. Predictions are out-of-fold.)

Writes reports/early_need.json. Run: uv run python ml/early_need.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cost_model import survival_rows
from feed_sim import CLASS_DAYS, load_population
from features import REPORTS

DRAWS = 20
WHO = {"all": (0, 90), "listed under 30 days": (0, 30), "listed 30 to 90 days": (30, 90)}


def main() -> None:
    pop, (_, need) = load_population()
    y, eligible, rng = pop["y"].to_numpy(), pop["eligible"].to_numpy(), np.random.default_rng(0)
    rows = []
    for _ in range(DRAWS):
        stay = np.full(len(y), np.inf)
        for k, (a, b) in enumerate(CLASS_DAYS):
            stay[y == k] = rng.uniform(a, b, (y == k).sum())
        waited = rng.uniform(0, 90, len(y))
        live = eligible & (stay > waited)
        for who, (lo, hi) in WHO.items():
            m = live & (waited >= lo) & (waited < hi)
            long_, w = y[m] == 4, waited[m]
            score = need[m, 4] / survival_rows(need[m], w[:, None])[:, 0]
            top = lambda s: long_[s >= np.quantile(s, 0.9)].mean()
            rows.append({"pets": who, "in the feed": m.sum(), "wait 100+ days": long_.mean(),
                         "AUC, days waited": roc_auc_score(long_, w), "AUC, need": roc_auc_score(long_, score),
                         "top tenth right, days waited": top(w), "top tenth right, need": top(score)})
    res = pd.DataFrame(rows).groupby("pets", sort=False).mean().round(3)
    (REPORTS / "early_need.json").write_text(json.dumps(res.to_dict("index"), indent=1))
    print(res.T.to_string())


if __name__ == "__main__":
    main()
