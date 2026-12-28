"""Outcome-free custom scheduling. Shared entry point for CLI and dashboard."""

import csv
import io
import json
import re
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from .dispatch import validate
from .policy import P
from .workshop import RES, calendar, candidates, check_config, greedy, solve


def check_custom(c):
    def integer(value, lo=0, hi=10**9):
        if type(value) is not int or not lo <= value <= hi:
            raise ValueError(f"需要 {lo} 至 {hi} 的整数，收到 {value!r}")

    if not isinstance(c, dict) or "scenarios" in c:
        raise ValueError("请使用单一车间配置，参照 examples/workshop.json")
    integer(c["days"], 1, 14)
    integer(c["shift_start"], 0, 23)
    integer(c["shift_hours"], 1, 24 - c["shift_start"])
    integer(c["limit"], 0, 500)
    integer(c["bays"], 0, 20)
    for key in RES.values():
        integer(c[key])
    if type(c["discount"]) not in (float, int) or not 0 < c["discount"] <= 1:
        raise ValueError("discount 应大于 0 且不超过 1")
    if not isinstance(c["staff"], list):
        raise TypeError("staff 应为数组")
    for t in c["staff"]:
        if not isinstance(t["tech"], str) or not re.fullmatch(
            r"[\w][\w .-]{0,39}", t["tech"]
        ):
            raise ValueError("请使用字母、数字或汉字开头的技师代号")
        integer(t["skill"], 1, 3)
        if not isinstance(t["days"], list) or len(set(t["days"])) != len(t["days"]):
            raise ValueError("技师出勤日须为不重复的列表")
        for day in t["days"]:
            integer(day, 1, c["days"])
    if set(c["jobs"]) != {"A", "B", "C"}:
        raise ValueError("请配置 A、B、C 三种工单")
    for spec in c["jobs"].values():
        integer(spec["hours"], 1, 24)
        integer(spec["skill"], 1, 3)
        for field in RES:
            integer(spec[field])
    check_config(c)


def parse(orders_bytes, config_bytes):
    c = json.loads(config_bytes.decode("utf-8-sig"))
    try:
        check_custom(c)
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"配置字段缺失或类型不符 {e}") from e
    try:
        rows = csv.reader(io.StringIO(orders_bytes.decode("utf-8-sig")), strict=True)
        for i, row in enumerate(rows, 1):
            if len(row) != 7:
                raise ValueError(f"CSV 第 {i} 行字段数应为 7")
    except csv.Error as exc:
        raise ValueError(f"CSV 格式错误 {exc}") from exc
    data = pd.read_csv(
        io.BytesIO(orders_bytes),
        encoding="utf-8-sig",
        index_col=False,
        dtype={"vehicle_id": "string"},
    )
    if data.empty or set(data.columns) != {"vehicle_id", "job", *P}:
        raise ValueError("仅允许非空 CSV，列为 vehicle_id,job,p0,p1,p2,p3,p4")
    if not data.vehicle_id.str.fullmatch("[1-9][0-9]{0,17}", na=False).all():
        raise ValueError("车辆编号须为不超过 18 位的正整数")
    data["vehicle_id"] = data.vehicle_id.astype("int64")
    if data.vehicle_id.duplicated().any():
        raise ValueError("单批车号不得重复")
    if not data.job.isin(["A", "B", "C"]).all():
        raise ValueError("工单类型须为 A、B 或 C")
    if any(pd.api.types.is_bool_dtype(data[p]) for p in P):
        raise ValueError("概率必须为数值")
    try:
        q = candidates(data, c)
    except (ValueError, TypeError) as e:
        raise ValueError("每行需要五个非负有限概率，合计为 1") from e
    return q, c


def schedule_bytes(orders_bytes, config_bytes):
    q, c = parse(orders_bytes, config_bytes)
    plan, stats = solve(q, c)
    validate(plan, c, q)
    benchmark = {}
    for method in ["greedy", "density"]:
        other = greedy(q, c, method)
        validate(other, c, q)
        benchmark[method] = float(other.discounted_gain.sum())
    left = q[~q.vehicle_id.isin(plan.vehicle_id)].copy()
    shifts = calendar(c)

    def reason(row):
        j = c["jobs"][row.job]
        if row.gain <= 0:
            return "预期代价降幅非正"
        if j["hours"] > c["shift_hours"]:
            return "所需工时超过单班时长"
        if not any(w["skill"] >= j["skill"] for w in shifts):
            return "无符合技能要求的可用班次"
        if len(plan) >= c["limit"]:
            return "批次名额已满"
        blockers = [
            name
            for key, name in zip(RES, ["预算", "A件", "B件"])
            if plan[key].sum() + j[key] > c[RES[key]]
        ]
        if blockers:
            return "剩余" + "、".join(blockers) + "不足"
        return "现有排程下无可插入的合格连续时段"

    left["reason"] = [reason(r) for r in left.itertuples()]
    byday = pd.DataFrame(
        [
            {
                "day": d,
                "vehicles": len(p),
                "hours": int(p.hours.sum()),
                "spend": int(p.spend.sum()),
                "used_a": int(p.part_a.sum()),
                "used_b": int(p.part_b.sum()),
                "objective": float(p.discounted_gain.sum()),
            }
            for d in range(1, c["days"] + 1)
            for p in [plan[plan.day == d]]
        ]
    )
    summary = dict(
        submitted=len(q),
        scheduled=len(plan),
        unassigned=len(left),
        objective=float(plan.discounted_gain.sum()),
        hours=int(plan.hours.sum()),
        spend=int(plan.spend.sum()),
        budget=c["budget"],
        used_a=int(plan.part_a.sum()),
        used_b=int(plan.part_b.sum()),
        baseline_objectives=benchmark,
        **stats,
    )
    files = {
        k: v.to_csv(index=False).encode("utf-8-sig")
        for k, v in [
            ("work_orders.csv", plan),
            ("unassigned.csv", left),
            ("daily.csv", byday),
        ]
    }
    files["summary.json"] = json.dumps(
        summary, indent=2, ensure_ascii=False, allow_nan=False
    ).encode("utf8")
    return summary, plan, left, byday, files


def archive(files):
    buf = io.BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()
