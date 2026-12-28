"""Scenario-based multi-day scheduling. Solver input does not contain labels."""

import json
import time
from copy import deepcopy
from hashlib import blake2b
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .policy import GAIN, P

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "docs" / "workshop.json"
FIELDS = [
    "vehicle_id",
    "job",
    "day",
    "tech",
    "skill",
    "bay",
    "start",
    "end",
    "hours",
    "spend",
    "part_a",
    "part_b",
    "risk",
    "gain",
    "discounted_gain",
]
RES = {"spend": "budget", "part_a": "stock_a", "part_b": "stock_b"}


def scenarios(path=CONFIG):
    cfg = json.loads(Path(path).read_text(encoding="utf8"))
    items = cfg.pop("scenarios")
    for change in items:
        c = deepcopy(cfg)
        c.update(change)
        if c.pop("add_senior", False):
            c["staff"].append(
                {"tech": "T05", "skill": 3, "days": list(range(1, c["days"] + 1))}
            )
        yield c


def check_config(c):
    if any(
        not isinstance(c[k], int) or c[k] < 0
        for k in ("bays", "budget", "stock_a", "stock_b", "limit", "shift_start")
    ):
        raise ValueError("Invalid capacity")
    if not 0 < c["discount"] <= 1 or c["days"] < 1 or c["shift_hours"] < 1:
        raise ValueError("Invalid calendar or discount")
    if len({w["tech"] for w in c["staff"]}) != len(c["staff"]):
        raise ValueError("Duplicate technician")
    if not np.isclose(sum(v["share"] for v in c["jobs"].values()), 1):
        raise ValueError("Invalid job mixture")
    for j in c["jobs"].values():
        if (
            min(j["hours"], j["skill"]) <= 0
            or min(j[k] for k in RES) < 0
            or j["share"] < 0
        ):
            raise ValueError("Invalid job")


def calendar(c):
    # A technician keeps the same bay for one whole shift. Higher grades can
    # perform all lower-grade jobs at the same cost and duration.
    shifts = []
    for d in range(1, c["days"] + 1):
        staff = sorted(
            [w for w in c["staff"] if d in w["days"]],
            key=lambda w: (-w["skill"], w["tech"]),
        )
        for bay, w in enumerate(staff[: c["bays"]], 1):
            shifts.append(
                {"day": d, "tech": w["tech"], "skill": w["skill"], "bay": bay}
            )
    return shifts


def job_kind(seed, vehicle_id, cuts, kinds):
    # Stable simulated work requirements; no relationship to observed repairs.
    raw = blake2b(f"{seed}/{int(vehicle_id)}".encode(), digest_size=8).digest()
    u = int.from_bytes(raw, "big") / 2**64
    return kinds[min(len(kinds) - 1, np.searchsorted(cuts, u, side="right"))]


def candidates(pred, c):
    check_config(c)
    p = pred[P].to_numpy(dtype=float)
    if (
        pred.vehicle_id.duplicated().any()
        or pred.vehicle_id.isna().any()
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(axis=1), 1, atol=1e-7, rtol=0)
    ):
        raise ValueError("Require unique vehicles and five valid probabilities")
    kinds = list(c["jobs"])
    cuts = np.cumsum([c["jobs"][j]["share"] for j in kinds])
    out = pred[["vehicle_id"]].copy()
    if "job" in pred:
        if not pred.job.isin(kinds).all():
            raise ValueError("Unknown job type")
        out["job"] = pred.job
    else:
        out["job"] = [job_kind(c["seed"], v, cuts, kinds) for v in out.vehicle_id]
    out["risk"] = p[:, 3] + p[:, 4]
    out["gain"] = p @ GAIN
    return out.sort_values(["gain", "vehicle_id"], ascending=[False, True]).reset_index(
        drop=True
    )


def pool(orders, c):
    # No feasible solution can take more than limit jobs of any one type.
    active = orders.loc[orders.gain > 0].sort_values(
        ["gain", "vehicle_id"], ascending=[False, True]
    )
    return active.groupby("job", sort=False).head(c["limit"]).copy()


def record(w, job, start, order, c):
    spec = c["jobs"][job]
    return dict(
        **w,
        job=job,
        start=start,
        end=start + spec["hours"],
        vehicle_id=order.vehicle_id,
        risk=order.risk,
        gain=order.gain,
        discounted_gain=order.gain * c["discount"] ** (w["day"] - 1),
        **{k: spec[k] for k in ("hours", *RES)},
    )


def greedy(orders, c, method):
    if method not in ("greedy", "density"):
        raise ValueError(method)
    shifts = calendar(c)
    start = c["shift_start"]
    next_time = [start] * len(shifts)
    left = {k: c[v] for k, v in RES.items()}
    plan = []
    q = pool(orders, c)
    if method == "density":
        q["density"] = q.gain / q.job.map({k: v["hours"] for k, v in c["jobs"].items()})
        q = q.sort_values(["density", "vehicle_id"], ascending=[False, True])
    for item in q.itertuples():
        if len(plan) >= c["limit"]:
            break
        spec = c["jobs"][item.job]
        if any(spec[k] > left[k] for k in RES):
            continue
        options = [
            (w["day"], next_time[i], w["skill"], i)
            for i, w in enumerate(shifts)
            if w["skill"] >= spec["skill"]
            and next_time[i] + spec["hours"] <= start + c["shift_hours"]
        ]
        if not options:
            continue
        i = min(options)[-1]
        plan.append(record(shifts[i], item.job, next_time[i], item, c))
        next_time[i] += spec["hours"]
        for k in left:
            left[k] -= spec[k]
    return pd.DataFrame(plan, columns=FIELDS).sort_values(["day", "bay", "start"])


def solve(orders, c):
    """Integer shift counts, continuous cumulative benefit by day and job type."""
    check_config(c)
    shifts = calendar(c)
    q = pool(orders, c)
    queues = {j: list(g.itertuples()) for j, g in q.groupby("job")}
    x = [
        (i, j)
        for i, w in enumerate(shifts)
        for j in queues
        if w["skill"] >= c["jobs"][j]["skill"]
    ]
    if not x:
        return pd.DataFrame(columns=FIELDS), {
            "status": "optimal",
            "gap": 0.0,
            "bound": 0.0,
            "seconds": 0.0,
        }
    n = len(x)
    days = c["days"]
    beta = c["discount"]
    z = [(d, j) for d in range(1, days + 1) for j in queues]
    obj = np.zeros(n + len(z))
    bounds = np.full(len(obj), np.inf)
    coeff = []
    rhs = []

    def le(row, b):
        coeff.extend((len(rhs), k, v) for k, v in row.items() if v != 0)
        rhs.append(b)

    for k, (_, j) in enumerate(x):
        bounds[k] = c["shift_hours"] // c["jobs"][j]["hours"]
    for i in range(len(shifts)):
        le(
            {k: c["jobs"][j]["hours"] for k, (idx, j) in enumerate(x) if idx == i},
            c["shift_hours"],
        )
    le(dict.fromkeys(range(n), 1), c["limit"])
    for field, key in RES.items():
        le({k: c["jobs"][j][field] for k, (_, j) in enumerate(x)}, c[key])
    for j, items in queues.items():
        le({k: 1 for k, (_, kind) in enumerate(x) if kind == j}, len(items))
    for k, (d, j) in enumerate(z, n):
        obj[k] = -(beta ** (d - 1) - (beta**d if d < days else 0))
        idx = [
            a for a, (i, kind) in enumerate(x) if kind == j and shifts[i]["day"] <= d
        ]
        # Concave prefix sum S(m): every segment is a global upper bound.
        # z <= S(r) + gain[r+1] * (cumulative count - r).
        prefix = 0.0
        for r, order in enumerate(queues[j]):
            slope = order.gain
            terms = dict.fromkeys(idx, -slope)
            terms[k] = 1.0
            le(terms, prefix - r * slope)
            prefix += slope
        bounds[k] = prefix
    row, col, val = zip(*coeff)
    matrix = coo_matrix((val, (row, col)), shape=(len(rhs), len(obj))).tocsc()
    t = time.monotonic()
    res = milp(
        obj,
        integrality=np.r_[np.ones(n), np.zeros(len(z))],
        bounds=Bounds(0, bounds),
        constraints=LinearConstraint(matrix, -np.inf, rhs),
        options={"time_limit": 60.0, "mip_rel_gap": 1e-8},
    )
    if not res.success:
        raise RuntimeError(f"MILP did not certify optimality: {res.message}")
    sol = np.rint(res.x[:n]).astype(int)
    if not np.allclose(res.x[:n], sol, atol=1e-5, rtol=0):
        raise RuntimeError("Invalid integrality")
    plan = []
    cursor = dict.fromkeys(queues, 0)
    for i, w in enumerate(shifts):
        assignments = []
        for a, (worker, j) in enumerate(x):
            if worker != i:
                continue
            for _ in range(sol[a]):
                assignments.append(queues[j][cursor[j]])
                cursor[j] += 1
        start = c["shift_start"]
        for item in sorted(assignments, key=lambda r: (-r.gain, r.vehicle_id)):
            plan.append(record(w, item.job, start, item, c))
            start += c["jobs"][item.job]["hours"]
    total = sum(r["discounted_gain"] for r in plan)
    if not np.isclose(total, -res.fun, atol=1e-5, rtol=1e-8):
        raise RuntimeError("Objective reconstruction failed")
    return pd.DataFrame(plan, columns=FIELDS), {
        "status": "optimal",
        "gap": res.mip_gap,
        "bound": -res.mip_dual_bound,
        "seconds": time.monotonic() - t,
    }
