import io
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from src.intake import archive, schedule_bytes

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
ORDERS = (EXAMPLES / "work_orders.csv").read_bytes()
CONFIG = (EXAMPLES / "workshop.json").read_bytes()


def test_example_exports():
    summary, plan, left, daily, files = schedule_bytes(ORDERS, CONFIG)
    source = pd.read_csv(io.BytesIO(ORDERS))
    assert set(plan.vehicle_id).isdisjoint(left.vehicle_id)
    assert set(plan.vehicle_id) | set(left.vehicle_id) == set(source.vehicle_id)
    original_jobs = source.set_index("vehicle_id").job
    for frame in (plan, left):
        assert frame.job.tolist() == frame.vehicle_id.map(original_jobs).tolist()
    assert summary["scheduled"] == len(plan) > 0
    assert summary["unassigned"] == len(left) > 0
    assert daily.vehicles.sum() == len(plan)
    expected = {"work_orders.csv", "unassigned.csv", "daily.csv", "summary.json"}
    assert set(files) == expected
    with ZipFile(io.BytesIO(archive(files))) as zipped:
        assert set(zipped.namelist()) == expected
        assert json.loads(zipped.read("summary.json")) == summary
        for name in expected:
            assert zipped.read(name) == files[name]


def test_zero_budget_schedules_nothing():
    config = json.loads(CONFIG)
    config["budget"] = 0
    summary, plan, left, daily, _ = schedule_bytes(ORDERS, json.dumps(config).encode())
    assert plan.empty and summary["scheduled"] == 0
    assert len(left) == summary["submitted"]
    assert daily.vehicles.sum() == 0


@pytest.mark.parametrize(
    "change", ["label", "negative", "sum", "infinite", "missing", "duplicate", "job"]
)
def test_invalid_orders_rejected(change):
    orders = pd.read_csv(io.BytesIO(ORDERS))
    if change == "label":
        orders["label"] = 4
    elif change == "negative":
        orders.loc[0, "p0"] = -0.1
    elif change == "sum":
        orders.loc[0, "p0"] = 0.8
    elif change == "infinite":
        orders.loc[0, "p0"] = float("inf")
    elif change == "missing":
        orders.loc[0, "p0"] = float("nan")
    elif change == "duplicate":
        orders.loc[1, "vehicle_id"] = orders.loc[0, "vehicle_id"]
    elif change == "job":
        orders.loc[0, "job"] = "D"
    with pytest.raises(ValueError):
        schedule_bytes(orders.to_csv(index=False).encode(), CONFIG)


@pytest.mark.parametrize("change", ["day", "duplicate_tech"])
def test_invalid_roster_rejected(change):
    config = json.loads(CONFIG)
    if change == "day":
        config["staff"][0]["days"].append(config["days"] + 1)
    else:
        config["staff"][1]["tech"] = config["staff"][0]["tech"]
    with pytest.raises(ValueError):
        schedule_bytes(ORDERS, json.dumps(config).encode())
