"""Turn the 5 wait-class probabilities into expected days in care.

Assumption (documented in the writeup): within a class, the adoption day is spread
evenly over the class's range. The classes are
  0: day 0 | 1: days 1-7 | 2: days 8-30 | 3: days 31-90 | 4: still waiting at day 100
(the data has no adoptions between day 91 and 100). Nothing is known about class 4
beyond day 100, so the main number is capped at a planning window:

  care_days(p, horizon=90)  = E[min(T, 90)], fully determined by the 5 probabilities
  remaining_days(p, waited, horizon) = expected care-days in the next `horizon` days
      for a pet already listed `waited` days. Past day 100 the model has no
      information, so class-4 mass is treated as staying the whole window.

Run as a script to evaluate on out-of-fold predictions:
  uv run python ml/care_days.py [oof_file]   (default artifacts/oof_lgbm_tab.csv)
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from cv import ARTIFACTS
from features import REPORTS

# Class k covers adoption day T in [EDGES[k], EDGES[k+1]); class 4 starts at day 91.
EDGES = np.array([0.0, 1.0, 8.0, 31.0, 91.0])


def survival(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    """S(t) = P(T > t) for each row of p (n, 5), at each time in t (m,). Returns (n, m)."""
    p = np.atleast_2d(p)
    t = np.asarray(t, dtype=float)
    S = np.repeat(p[:, [4]], len(t), axis=1)  # class 4 never adopted inside the window
    for k in range(4):
        lo, hi = EDGES[k], EDGES[k + 1]
        frac_left = np.clip((hi - t) / (hi - lo), 0.0, 1.0)  # share of class k still waiting at t
        S += p[:, [k]] * frac_left[None, :]
    return S


def _integrate(p: np.ndarray, a: float, b: float, step: float = 0.25) -> np.ndarray:
    """Integral of S(t) dt from a to b. S is piecewise linear with knots at EDGES, so the
    trapezoid rule on a grid that includes those knots is exact."""
    grid = np.unique(np.concatenate([np.arange(a, b + step / 2, step), EDGES[(EDGES > a) & (EDGES < b)], [a, b]]))
    return np.trapezoid(survival(p, grid), grid, axis=1)


def care_days(p: np.ndarray, horizon: float = 90.0) -> np.ndarray:
    return _integrate(p, 0.0, horizon)


def remaining_days(p: np.ndarray, waited: float, horizon: float = 30.0) -> np.ndarray:
    s0 = survival(p, np.array([waited]))[:, 0]
    return _integrate(p, waited, waited + horizon) / np.maximum(s0, 1e-9)


def quantile_day(p: np.ndarray, q: float) -> np.ndarray:
    """Day by which a share q of similar pets has been adopted (inf if beyond day 100)."""
    p = np.atleast_2d(p)
    grid = np.arange(0.0, 91.25, 0.25)  # through day 91, where class 3 ends
    S = survival(p, grid)
    reached = S <= (1 - q)
    out = np.where(reached.any(axis=1), grid[reached.argmax(axis=1)], np.inf)
    return out


# "Observed" capped care-days per class under the same even-spread assumption.
OBSERVED_CAPPED_90 = care_days(np.eye(5), 90.0)


def main(oof_file: str = "oof_lgbm_tab.csv") -> None:
    oof = pd.read_csv(ARTIFACTS / oof_file)
    P = oof[[f"p{k}" for k in range(5)]].to_numpy()
    y = oof.y.to_numpy()
    pred = care_days(P, 90.0)
    obs = OBSERVED_CAPPED_90[y]
    prior = np.bincount(y, minlength=5) / len(y)
    prior_pred = care_days(prior[None, :], 90.0)[0]

    dec = pd.qcut(pred, 10, labels=False)
    calib = (pd.DataFrame({"pred": pred, "obs": obs, "d": dec}).groupby("d")
             .agg(pred=("pred", "mean"), obs=("obs", "mean"), n=("obs", "size")).round(1))
    out = {
        "oof_file": oof_file,
        "observed_capped_days_per_class": OBSERVED_CAPPED_90.round(2).tolist(),
        "mean_pred_days": round(float(pred.mean()), 2),
        "mean_obs_days": round(float(obs.mean()), 2),
        "mae_model": round(float(np.abs(pred - obs).mean()), 2),
        "mae_prior_only": round(float(np.abs(prior_pred - obs).mean()), 2),
        "pred_range_p5_p95": np.percentile(pred, [5, 95]).round(1).tolist(),
        "deciles": calib.reset_index(drop=True).to_dict("records"),
        "example": {
            "proba": P[0].round(3).tolist(),
            "care_days_90": round(float(pred[0]), 1),
            "remaining_30_after_0_10_60_120": [round(float(remaining_days(P[:1], w, 30.0)[0]), 1)
                                              for w in (0, 10, 60, 120)],
            "median_day": float(quantile_day(P[:1], 0.5)[0]),
        },
    }
    (REPORTS / "stay_care_days.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "deciles"}, indent=2))
    print(calib.to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
