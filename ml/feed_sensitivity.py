"""Does the need ranking still help if our made-up donors are wrong? SYNTHETIC donors.

feed_sim.py invents donors with fixed behaviour. Here every invented number is drawn at random
from a wide range, many times, and each feed order meets the same donors (paired runs). The
results say what holds across all those worlds, and which assumption matters most.

Compared with showing the newest listing first:
  long share   points more of the money that reach pets that really waited 100+ days
  raised       total money, as a ratio
Writes reports/feed_sensitivity.json. Run: uv run python ml/feed_sensitivity.py [worlds]
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import get_context

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.stats import qmc, spearmanr

from features import REPORTS
from feed_sim import ART, Sim, load_population

RANGES = {  # (low, high, log scale)
    "pull of an appealing photo": (0.0, 1.5, False),
    "how well we predict appeal": (0.2, 0.7, False),
    "donors a day": (30, 600, True),
    "chance to look at one more pet": (0.60, 0.95, False),
    "chance to sponsor a pet seen": (0.005, 0.10, True),
    "size of gifts": (0.5, 3.0, True),
    "share who only look at dogs": (0.15, 0.60, False),
}
ORDERS = ["newest", "random", "appeal", "longest waiting, rotating", "need", "need, rotating"]
_POP = None


def _init():
    global _POP
    _POP = load_population()


def world(args):
    k, v = args
    pop, P = _POP
    dogs = v["share who only look at dogs"]
    kw = dict(beta=v["pull of an appealing photo"], r=v["how well we predict appeal"], donors=int(round(v["donors a day"])),
              cont=v["chance to look at one more pet"], rate=v["chance to sponsor a pet seen"], gift_scale=v["size of gifts"],
              filters=(("dog", dogs), ("cat", 0.8 - dogs), ("all", 0.2)))
    return [{"world": k, "order": o, **v, **Sim(pop, P, seed=1000 + k, **kw).run(o)} for o in ORDERS]


def spread(x) -> dict:
    q = np.quantile(x, [0.05, 0.5, 0.95])
    return {"p5": round(float(q[0]), 3), "median": round(float(q[1]), 3), "p95": round(float(q[2]), 3)}


def main(n: int = 200) -> None:
    u = qmc.LatinHypercube(d=len(RANGES), seed=0).random(n)
    worlds = []
    for row in u:
        worlds.append({name: float(np.exp(np.log(a) + x * np.log(b / a)) if log else a + x * (b - a))
                       for x, (name, (a, b, log)) in zip(row, RANGES.items())})
    t0 = time.time()
    with get_context("spawn").Pool(os.cpu_count(), initializer=_init) as pool:
        rows = [r for part in pool.imap_unordered(world, list(enumerate(worlds))) for r in part]
    res = pd.DataFrame(rows).sort_values(["world", "order"])
    res.to_csv(ART / "feed_sensitivity_runs.csv", index=False)
    long_, raised, matched = (res.pivot(index="world", columns="order", values=c) for c in ("long_share_of_money", "raised", "matched_share"))
    out = {"synthetic": True, "worlds": n, "ranges": {k: list(v[:2]) for k, v in RANGES.items()},
           "share_to_100plus_day_pets": {o: spread(long_[o]) for o in ORDERS}, "compared_with_newest_first": {}}
    for o in ORDERS[1:]:
        gain, ratio = 100 * (long_[o] - long_["newest"]), raised[o] / raised["newest"]
        reach = raised[o] * long_[o] / (raised["newest"] * long_["newest"])
        out["compared_with_newest_first"][o] = {
            "points_more_to_100plus_day_pets": spread(gain), "worlds_with_more_to_100plus_day_pets": round(float((gain > 0).mean()), 3),
            "raised_ratio": spread(ratio), "worlds_that_raise_at_least_as_much": round(float((ratio >= 1).mean()), 3),
            "money_reaching_100plus_day_pets_ratio": spread(reach),
            "care_cost_covered_ratio": spread(matched[o] / matched["newest"])}
    # The model against its free rival: the same rotation, ordered by days waited.
    ours, rival = (raised[o] * long_[o] for o in ("need, rotating", "longest waiting, rotating"))
    out["need_against_longest_waiting"] = {"money_reaching_100plus_day_pets_ratio": spread(ours / rival),
                                           "worlds_where_need_sends_more": round(float((ours > rival).mean()), 3)}
    inputs = pd.DataFrame(worlds)
    o = "need, rotating"
    for name, y in (("raised_ratio", raised[o] / raised["newest"]), ("points_to_100plus_day_pets", long_[o] - long_["newest"])):
        out[f"what_moves_{name}_(rank correlation)"] = {c: round(float(spearmanr(inputs[c], y).statistic), 2) for c in inputs}
    (REPORTS / "feed_sensitivity.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), f"\n{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
