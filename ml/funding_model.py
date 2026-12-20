"""Funds raised against running cost, per 1,000 visitors to the sponsor pages.

There is no donation data for PetFinder.my, so this is an estimate from published benchmarks,
with a low, central and high value for every input. Sources and assumptions are in
funding_inputs.json. The point is the range and what it depends on, not the central number.

  raised per 1,000 visitors, first year
    = 1000 x share who give x gift x ((1 - share monthly) + share monthly x payments in year 1)

Running cost = payment fees + one small server + staff time. Staff check each new rescuer's identity
result, clinic receipts, possible copies and sponsors' reports. Givers drive most of that work, so it
is worked out from the same funds case. Every rescuer paid is assumed to be new, which is the most
work there could be.

Writes reports/funding_model.json and web/public/models/fees.json (fees shown at checkout).
Run: uv run python ml/funding_model.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cost_model import daily_cost, funding_goal, one_off_cost
from cv import ARTIFACTS
from features import REPORTS, ROOT, load_train

IN = json.loads((Path(__file__).parent / "funding_inputs.json").read_text())
KEYS = list(IN["funds"])
MONTHLY_VISITORS = (1_000, 10_000, 100_000)


def fee(method: str, rm: float) -> float:
    f = IN["fees"][method]
    return f["pct"] * rm + f["fixed"]


def per_1000(v: dict) -> dict:
    givers = 1000 * v["share_who_give"]
    once, monthly = givers * (1 - v["share_monthly"]), givers * v["share_monthly"]
    mix = IN["fees"]["one_off_mix"]
    gift, n = v["gift_rm"], v["payments_first_year"]
    fees_once = once * sum(w * fee(m, gift) for m, w in mix.items() if m != "basis")
    fees_monthly = monthly * n * fee("autodebit", gift)
    raised = once * gift + monthly * n * gift
    return {"givers": round(givers, 1), "raised_rm": round(raised, 1), "from_monthly_share": round(monthly * n * gift / raised, 3),
            "payment_fees_rm": round(fees_once + fees_monthly, 1), "fees_share": round((fees_once + fees_monthly) / raised, 4)}


def vet_money(df) -> dict:
    """Share of 90-day care cost that is vet items, and the average bill, at individual prices."""
    p = pd.read_csv(ARTIFACTS / "oof_cal_vector_seg_text.csv").set_index("PetID").loc[df.PetID][[f"p{k}" for k in range(5)]].to_numpy()
    g = funding_goal(df, p, 0.0, 90.0, carer="individual")
    items = one_off_cost(df, p, np.zeros(len(df)), 90.0, "private").to_numpy()
    return {"share_of_cost": float(g.one_off.sum() / g.goal.sum()), "average_bill_rm": float(items.sum() / (items > 0).sum())}


def staff(funds: dict, vet: dict, case: str) -> dict:
    """Staff time and identity checks behind the first year's funds from 1,000 visitors."""
    s = IN["staff"]
    hourly = s["wage_rm_month"] * (1 + s["employer_extra"]) / s["productive_hours_month"]
    rescuers = funds["givers"]  # at most one new rescuer per giver
    receipts = (funds["raised_rm"] - funds["payment_fees_rm"]) * vet["share_of_cost"] / vet["average_bill_rm"]
    minutes = {"identity": rescuers * s["minutes_per_new_rescuer"][case], "receipts": receipts * s["minutes_per_clinic_receipt"][case],
               "flagged listings": s["new_listings_per_1000_visitors"][case] * s["share_of_listings_checked"] * s["minutes_per_listing_check"][case],
               "reports": s["reports_per_1000_visitors"][case] * s["minutes_per_report"][case]}
    checks = rescuers * s["identity_check_usd"] * IN["hosting"]["usd_to_myr"]
    total = sum(minutes.values())
    return {"minutes": {k: round(v, 1) for k, v in minutes.items()}, "hours": round(total / 60, 2), "hourly_rm": round(hourly, 2),
            "staff_rm": round(total / 60 * hourly, 1), "identity_checks_rm": round(checks, 1), "total_rm": round(total / 60 * hourly + checks, 1)}


def main() -> None:
    cases = {c: {k: IN["funds"][k][c] for k in KEYS} for c in ("low", "central", "high")}
    funds = {c: per_1000(v) for c, v in cases.items()}
    # Change one input at a time from the central case.
    swing = {k: {c: per_1000({**cases["central"], k: IN["funds"][k][c]})["raised_rm"] for c in ("low", "high")} for k in KEYS}

    h = IN["hosting"]
    server = h["server_usd_month"] * h["usd_to_myr"]
    hosting = {f"{n:,} visitors a month": round(server / (n / 1000), 2) for n in MONTHLY_VISITORS}
    df = load_train()
    vet = vet_money(df)
    people = {c: {work: staff(funds[c], vet, work) for work in ("low", "central", "high")} for c in funds}

    def left(c, work, visitors=10_000):
        """Share of the money raised that is left for pets after every running cost."""
        cost = funds[c]["payment_fees_rm"] + server / (visitors / 1000) + people[c][work]["total_rm"]
        return round(1 - cost / funds[c]["raised_rm"], 3)

    pets = df.Quantity.clip(lower=1).to_numpy()
    per_day = {c: round(float(daily_cost(df, carer=c).sum() / pets.sum()), 2) for c in ("shelter", "individual")}
    out = {
        "per": "1,000 visitors to the sponsor pages; monthly sponsors counted for their first year",
        "inputs": cases, "funds": funds, "one_input_at_a_time_raised_rm": swing,
        "hosting_rm_per_1000_visitors": hosting, "server_rm_per_month": round(server, 2),
        "visitors_a_month_that_pay_for_the_server": {c: round(1000 * server / (funds[c]["raised_rm"] - funds[c]["payment_fees_rm"])) for c in funds},
        "hosting_share_of_funds_at_10000_visitors": {c: round(server / 10 / funds[c]["raised_rm"], 4) for c in funds},
        "care_rm_per_pet_day": per_day,
        "pet_days_of_food_and_care_per_1000_visitors": {
            c: {carer: round((funds[c]["raised_rm"] - funds[c]["payment_fees_rm"]) / d) for carer, d in per_day.items()} for c in funds},
        "fee_on_a_gift_rm": {f"RM{g}": {m: round(fee(m, g), 2) for m in ("duitnow", "tng", "fpx", "card", "autodebit")} for g in (30, 50, 100)},
        "vet_items": {k: round(v, 3) for k, v in vet.items()},
        "staff_per_1000_visitors": people,
        "share_left_for_pets_at_10000_visitors": {c: {w: left(c, w) for w in ("low", "central", "high")} for c in funds},
    }
    (REPORTS / "funding_model.json").write_text(json.dumps(out, indent=1))
    fees = {m: {k: IN["fees"][m][k] for k in ("pct", "fixed")} for m in ("duitnow", "tng", "fpx", "card", "autodebit")}
    (ROOT / "web/public/models/fees.json").write_text(json.dumps({"source": IN["sources"]["billplz"], "checked": IN["checked"], **fees}))
    print(json.dumps({k: v for k, v in out.items() if k != "inputs"}, indent=1))


if __name__ == "__main__":
    main()
