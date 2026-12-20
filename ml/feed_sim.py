"""Simulated-donor study for the donor feed ranking. SYNTHETIC: the donors are made up.

What is real and what is assumed
--------------------------------
Real (from the data and our models):
  * the 14,993 pets, their out-of-fold calibrated stay predictions, their 90-day
    funding goals (week 3 cost model), and their predicted photo appeal (week 4);
  * how long each pet actually stayed: drawn uniformly inside its observed
    AdoptionSpeed class (class 4 = still waiting at the end of the simulation).
Assumed (varied in the sensitivity runs):
  * pets are listed uniformly over 90 days; the simulation runs 120 days;
  * DONORS_PER_DAY donors visit; 45% only look at dogs, 35% only at cats, 20% at all;
  * each donor scrolls the feed top-down: examines the next pet with probability
    CONTINUE (cascade model), and sponsors an examined pet with probability
    BASE_RATE * exp(beta * true_appeal_z) (capped at 1), then leaves;
  * a sponsorship is RM15/30/50/100 (35/35/20/10%), capped at the pet's remaining goal;
  * "true" appeal is what donors react to. We only see the model's prediction,
    which correlates with it at r (r = the photo model's measured out-of-sample
    correlation with Pawpularity, plus a more optimistic value);
  * fully funded pets leave the feed; adopted pets leave the feed;
  * only listings that meet the sponsor-feed bar (ml/need.py)
    are in the feed, for every ranker. Ineligible pets can still be adopted.

What the rankers may use: predictions, time listed, funding so far, impressions.
"need" uses the need score (the stay model on a standard presentation, out-of-fold);
"need (full model)" uses the ordinary prediction, for comparison.
Never the true stay or the true appeal.

Outcome metrics (per run, then mean and SD over seeds):
  raised            total RM donated
  matched_share     share of the real care cost (daily cost x days actually in care
                    during the simulation + one-off vet items) covered by money
                    earmarked to that pet
  surplus_share     share of donated money beyond the pet's real cost (it would go
                    to the rescuer's general fund: not lost, but not targeted)
  long_share_of_money  share of donated money that went to real long-stayers
  fast_share_of_money  share that went to pets adopted within 7 days
  sparse_share_of_money  share that went to eligible listings with fewer than 5 photos
  long_funded       share of real long-stayers (class 4) that got any sponsorship
  long_low_funded   same, for long-stayers in the bottom third of predicted appeal
  gini              inequality of funding/real-cost across pets that had costs

Usage: uv run python feed_sim.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cost_model import funding_goal, survival_rows
from features import REPORTS, load_train, photo_signals

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"

DAYS, LIST_DAYS = 120, 90
DONORS_PER_DAY = 150
CONTINUE, BASE_RATE, MAX_DEPTH = 0.85, 0.04, 40
AMOUNTS, AMOUNT_P = np.array([15, 30, 50, 100]), np.array([0.35, 0.35, 0.2, 0.1])
FILTERS = (("dog", 0.45), ("cat", 0.35), ("all", 0.20))
CLASS_DAYS = [(0, 1), (1, 8), (8, 31), (31, 91)]


def load_population() -> pd.DataFrame:
    df = load_train()
    oof = pd.read_csv(ART / "oof_cal_vector_seg_text.csv")
    assert (oof["PetID"].values == df["PetID"].values).all()
    P = oof[[f"p{k}" for k in range(5)]].to_numpy()
    nd = pd.read_csv(ART / "oof_need.csv")
    assert (nd["PetID"].values == df["PetID"].values).all()
    P_need = nd[[f"need_p{k}" for k in range(5)]].to_numpy()
    g = funding_goal(df, P, waited=0.0, horizon=90.0)
    app = photo_signals().set_index("PetID")["appeal"]
    appeal = np.array(df["PetID"].map(app), dtype=float)  # writable copy
    no_photo = np.isnan(appeal)
    appeal[no_photo] = np.nanpercentile(appeal, 5)  # a listing without a photo is unappealing
    return pd.DataFrame({
        "dog": (df["Type"] == 1).to_numpy(), "y": df["AdoptionSpeed"].to_numpy(),
        "goal": g["goal"].to_numpy(), "daily": g["daily_cost"].to_numpy(),
        "one_off": g["one_off"].to_numpy(), "appeal": appeal, "no_photo": no_photo,
        "eligible": nd["eligible"].to_numpy(bool), "photos": df["PhotoAmt"].to_numpy(),
    }), (P, P_need)


def zs(x):
    return (x - x.mean()) / (x.std() + 1e-12)


class Sim:
    def __init__(self, pop: pd.DataFrame, P: np.ndarray, seed: int, beta: float, r: float,
                 donors: int = DONORS_PER_DAY, cont: float = CONTINUE, rate: float = BASE_RATE,
                 gift_scale: float = 1.0, filters=FILTERS, rotation: float = 150.0):
        self.cont, self.gifts, self.filters, self.rotation = cont, AMOUNTS * gift_scale, filters, rotation
        rng = self.rng = np.random.default_rng(seed)
        n = self.n = len(pop)
        (self.P, self.P_need), self.beta, self.donors = P, beta, donors
        self.eligible = pop["eligible"].to_numpy()
        self.photos_lt5 = pop["photos"].to_numpy() < 5  # minimal listings within the eligible pool
        self.dog = pop["dog"].to_numpy()
        self.y = pop["y"].to_numpy()
        self.goal = pop["goal"].to_numpy()
        self.arrive = rng.uniform(0, LIST_DAYS, n)
        stay = np.full(n, np.inf)
        for k, (a, b) in enumerate(CLASS_DAYS):
            m = self.y == k
            stay[m] = rng.uniform(a, b, m.sum())
        self.leave = self.arrive + stay
        days_in_care = np.clip(np.minimum(self.leave, DAYS) - self.arrive, 0, None)
        self.real_cost = pop["daily"].to_numpy() * days_in_care + pop["one_off"].to_numpy()
        self.appeal_pred_z = zs(pop["appeal"].to_numpy())
        true_z = r * self.appeal_pred_z + np.sqrt(1 - r ** 2) * rng.standard_normal(n)
        self.sponsor_p = np.minimum(rate * np.exp(beta * true_z), 1.0)
        self.low_appeal = pop["appeal"].to_numpy() <= np.quantile(pop["appeal"], 1 / 3)
        self.funded = np.zeros(n)
        self.impr = np.zeros(n)
        self.impr_since = np.zeros(n)

    def need(self, day, live, full=False):
        """P(still waiting at day 100 | waited so far) x share of goal still open."""
        P = self.P if full else self.P_need
        waited = np.clip(day - self.arrive[live], 0, None)
        S = survival_rows(P[live], waited[:, None])[:, 0]
        p_long = P[live, 4] / np.maximum(S, 1e-9)
        return np.clip(p_long, 0, 1) * (1 - self.funded[live] / self.goal[live])

    def scores(self, ranker, day, live):
        if ranker == "newest":
            return self.arrive[live]
        if ranker == "appeal":
            return self.appeal_pred_z[live]
        if ranker == "random":
            return self.rng.random(live.sum())
        if ranker.startswith("longest waiting"):  # no model: days since the listing was posted
            waited = np.clip(day - self.arrive[live], 0, None)
            return waited if "rotating" not in ranker else (waited + 1) / (1 + self.impr_since[live] / self.rotation)
        if ranker == "need (full model)":
            return self.need(day, live, full=True)
        need = self.need(day, live)
        if ranker == "need":
            return need
        if ranker.startswith("need+appeal"):
            lam = float(ranker.split("@")[1])
            return zs(need) + lam * self.appeal_pred_z[live]
        if ranker == "need, rotating":
            # Pets shown many times without a sponsorship drift down so others get a turn.
            return need / (1 + self.impr_since[live] / self.rotation)
        raise ValueError(ranker)

    def run(self, ranker: str) -> dict:
        rng = self.rng
        for day in range(DAYS):
            live = ((self.arrive <= day) & (self.leave > day) & (self.funded < self.goal - 1e-9)
                    & self.eligible)
            idx = np.flatnonzero(live)
            order = idx[np.argsort(-self.scores(ranker, day, live), kind="stable")]
            feeds = {"all": order, "dog": order[self.dog[order]], "cat": order[~self.dog[order]]}
            names = [f for f, _ in self.filters]
            probs = [p for _, p in self.filters]
            choice = rng.choice(len(names), self.donors, p=probs)
            u = rng.random((self.donors, MAX_DEPTH, 2))
            amounts = rng.choice(self.gifts, self.donors, p=AMOUNT_P)
            for d in range(self.donors):
                feed = feeds[names[choice[d]]]
                depth = pos = 0
                while depth < MAX_DEPTH and pos < len(feed):
                    i = feed[pos]
                    pos += 1
                    if self.funded[i] >= self.goal[i] - 1e-9:
                        continue  # funded earlier today: no longer shown
                    self.impr[i] += 1
                    self.impr_since[i] += 1
                    if u[d, depth, 0] < self.sponsor_p[i]:
                        self.funded[i] += min(amounts[d], self.goal[i] - self.funded[i])
                        self.impr_since[i] = 0
                        break
                    depth += 1
                    if u[d, depth - 1, 1] > self.cont:
                        break
        return self.metrics()

    def metrics(self) -> dict:
        f, c = self.funded, self.real_cost
        listed = (self.arrive < DAYS) & self.eligible
        matched = np.minimum(f, c)
        long_ = (self.y == 4) & self.eligible
        share = np.sort((f / np.maximum(c, 1e-9))[listed & (c > 0)])
        k = np.arange(1, len(share) + 1)
        gini = float((2 * (k * share).sum() / (len(share) * share.sum())) - (len(share) + 1) / len(share))
        return {
            "raised": float(f.sum()),
            "matched_share": float(matched.sum() / c[listed].sum()),
            "surplus_share": float((f - matched).sum() / max(f.sum(), 1e-9)),
            "long_funded": float((f[long_] > 0).mean()),
            "long_low_funded": float((f[long_ & self.low_appeal] > 0).mean()),
            "long_share_of_money": float(f[long_].sum() / max(f.sum(), 1e-9)),
            "fast_share_of_money": float(f[self.y <= 1].sum() / max(f.sum(), 1e-9)),
            "sparse_share_of_money": float(f[self.photos_lt5].sum() / max(f.sum(), 1e-9)),
            "pets_funded_any": float((f > 0).mean()),
            "gini": gini,
        }


RANKERS = ["newest", "random", "appeal", "need (full model)", "need", "need+appeal@0.25",
           "need+appeal@0.5", "need, rotating"]


def main(seeds=(0, 1, 2)) -> None:
    pop, P = load_population()
    r_hat = json.loads((REPORTS / "photo_appeal.json").read_text())["chosen"]["pearson"]
    scenarios = {
        "base": dict(beta=0.5, r=r_hat),
        "donors ignore photos": dict(beta=0.0, r=r_hat),
        "donors care a lot about photos": dict(beta=1.0, r=r_hat),
        "better appeal model (r=0.6)": dict(beta=0.5, r=0.6),
        "4x more donors": dict(beta=0.5, r=r_hat, donors=4 * DONORS_PER_DAY),
    }
    rows = []
    t0 = time.time()
    for sname, kw in scenarios.items():
        for ranker in RANKERS:
            for s in seeds:
                m = Sim(pop, P, seed=s, **kw).run(ranker)
                rows.append({"scenario": sname, "ranker": ranker, "seed": s, **m})
            print(f"{sname:32s} {ranker:18s} {time.time() - t0:5.0f}s "
                  + " ".join(f"{k}={v:.3f}" for k, v in m.items() if k != "raised")
                  + f" raised={m['raised']:.0f}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(ART / "feed_sim_runs.csv", index=False)
    agg = res.groupby(["scenario", "ranker"], sort=False).agg(["mean", "std"])
    agg = agg.drop(columns="seed")
    out = {
        "synthetic": True,
        "assumptions": {"days": DAYS, "listing_days": LIST_DAYS, "donors_per_day": DONORS_PER_DAY,
                        "continue_prob": CONTINUE, "base_sponsor_rate": BASE_RATE,
                        "amounts": AMOUNTS.tolist(), "amount_p": AMOUNT_P.tolist(),
                        "filters": dict(FILTERS), "r_hat": r_hat, "seeds": list(seeds)},
        "scenarios": {k: {kk: vv for kk, vv in v.items()} for k, v in scenarios.items()},
        "results": {s: {r: {m: {"mean": round(float(agg.loc[(s, r), (m, "mean")]), 4),
                                "sd": round(float(agg.loc[(s, r), (m, "std")]), 4)}
                            for m in agg.columns.levels[0] if m != "seed"}
                        for r in RANKERS} for s in scenarios},
    }
    (REPORTS / "feed_sim.json").write_text(json.dumps(out, indent=2))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
