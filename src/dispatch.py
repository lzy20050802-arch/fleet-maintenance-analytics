"""Construct schedules without outcomes, then evaluate on the frozen labels."""

import json

import numpy as np
import pandas as pd

from .policy import COST, GAIN, P
from .workshop import RES, ROOT, calendar, candidates, greedy, scenarios, solve

OUT = ROOT / "results" / "v3"


def validate(plan, c, orders):
    if not plan.vehicle_id.is_unique or len(plan) > c["limit"]:
        raise ValueError("Invalid weekly allocation")
    if any(plan[k].sum() > c[key] for k, key in RES.items()):
        raise ValueError("Inventory or budget exceeded")
    shifts = {(w["day"], w["tech"]): (w["bay"], w["skill"]) for w in calendar(c)}
    lookup = orders.set_index("vehicle_id")
    for r in plan.itertuples():
        j = c["jobs"][r.job]
        ref = lookup.loc[r.vehicle_id]
        if r.job != ref.job or not np.isclose(r.gain, ref.gain) or r.gain <= 0:
            raise ValueError("Invalid work order")
        if shifts.get((r.day, r.tech)) != (r.bay, r.skill) or r.skill < j["skill"]:
            raise ValueError("Technician unavailable")
        if (
            r.start < c["shift_start"]
            or r.end > c["shift_start"] + c["shift_hours"]
            or r.end - r.start != r.hours
        ):
            raise ValueError("Invalid time")
        if any(getattr(r, k) != j[k] for k in ("hours", *RES)):
            raise ValueError("Job attributes differ")
        if not np.isclose(r.discounted_gain, r.gain * c["discount"] ** (r.day - 1)):
            raise ValueError("Discount mismatch")
    for key in ["bay", "tech"]:
        for _, block in plan.sort_values("start").groupby(["day", key]):
            if (block.start.to_numpy()[1:] < block.end.to_numpy()[:-1]).any():
                raise ValueError("Schedule conflict")


def plan_batch(pred, configs):
    frozen = []
    for c in configs:
        orders = candidates(pred, c)
        opt, info = solve(orders, c)
        for m in ["milp", "greedy", "density"]:
            plan = opt if m == "milp" else greedy(orders, c, m)
            validate(plan, c, orders)
            if plan.discounted_gain.sum() > opt.discounted_gain.sum() + 1e-4:
                raise ValueError("Baseline exceeds certificate")
            frozen.append(
                (c, m, plan, info if m == "milp" else {"status": "heuristic"})
            )
        print(
            c["id"],
            len(opt),
            round(opt.discounted_gain.sum(), 2),
            info["status"],
            flush=True,
        )
    return frozen


def evaluate(frozen, truth):
    summary = []
    frames = []
    if not truth.index.is_unique or not truth.isin(range(5)).all():
        raise ValueError("Invalid labels")
    for c, m, plan, info in frozen:
        y = truth.loc[plan.vehicle_id].to_numpy(dtype=int)
        discount = c["discount"] ** (plan.day.to_numpy(dtype=float) - 1)
        realized = float(discount @ GAIN[y])
        hours = c["shift_hours"]
        summary.append(
            dict(
                scenario=c["id"],
                scenario_zh=c["title"],
                method=m,
                scheduled=len(plan),
                hours=plan.hours.sum(),
                spend=plan.spend.sum(),
                budget=c["budget"],
                bays=c["bays"],
                staff=len(c["staff"]),
                stock_a=c["stock_a"],
                stock_b=c["stock_b"],
                used_a=plan.part_a.sum(),
                used_b=plan.part_b.sum(),
                objective=plan.discounted_gain.sum(),
                hits=int((y >= 3).sum()),
                realized=realized,
                cost=COST[truth.to_numpy(), 0].sum() - realized,
                capacity=c["limit"],
                days=c["days"],
                shift_hours=hours,
                shift_start=c["shift_start"],
                discount=c["discount"],
                bay_hours=c["bays"] * c["days"] * hours,
                roster_hours=sum(len(w["days"]) for w in c["staff"]) * hours,
                available_hours=len(calendar(c)) * hours,
                urgent_total=int((truth >= 3).sum()),
                **info,
            )
        )
        frames.append(plan.assign(scenario=c["id"], method=m))
    return pd.DataFrame(summary), pd.concat(frames, ignore_index=True)


def run(split, configs):
    folder = OUT / split
    folder.mkdir(parents=True, exist_ok=True)
    source = ROOT / "results" / (split + ".csv")
    pred = pd.read_csv(source, usecols=["vehicle_id", *P])
    frozen = plan_batch(pred, configs)
    truth = (
        pd.read_csv(source, usecols=["vehicle_id", "label"])
        .set_index("vehicle_id")
        .label
    )
    if set(pred.vehicle_id) != set(truth.index):
        raise ValueError("Prediction/label mismatch")
    summary, all_plans = evaluate(frozen, truth)
    summary.to_csv(folder / "summary.csv", encoding="utf-8-sig", index=False)
    all_plans.to_csv(folder / "schedules.csv", encoding="utf-8-sig", index=False)
    base = all_plans.query("method=='milp' and scenario=='base'").copy()
    base.to_csv(folder / "work_orders.csv", encoding="utf-8-sig", index=False)
    base.groupby("day").agg(
        vehicles=("vehicle_id", "size"),
        hours=("hours", "sum"),
        spend=("spend", "sum"),
        used_a=("part_a", "sum"),
        used_b=("part_b", "sum"),
        objective=("discounted_gain", "sum"),
    ).reindex(range(1, configs[0]["days"] + 1), fill_value=0).to_csv(
        folder / "daily.csv"
    )
    return summary


def main():
    configs = list(scenarios())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "assumptions.json").write_text(
        json.dumps(configs, ensure_ascii=False, indent=2), encoding="utf8"
    )
    for split in ("validation", "test"):
        print(split, flush=True)
        run(split, configs)


if __name__ == "__main__":
    main()
