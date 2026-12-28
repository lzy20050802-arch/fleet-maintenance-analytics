"""Independent checks for exported dispatch schedules."""

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_COLUMNS = {
    "scenario",
    "scenario_zh",
    "method",
    "scheduled",
    "hours",
    "spend",
    "budget",
    "bays",
    "staff",
    "stock_a",
    "stock_b",
    "used_a",
    "used_b",
    "objective",
    "hits",
    "realized",
    "cost",
    "gap",
}
SCHEDULE_COLUMNS = {
    "scenario",
    "method",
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
}


@pytest.mark.parametrize("split", ["test", "validation"])
def test_dispatch_export(split):
    folder = ROOT / "results" / "v3" / split
    summary_path, schedule_path = folder / "summary.csv", folder / "schedules.csv"
    if not summary_path.exists() or not schedule_path.exists():
        pytest.skip(f"v3 {split} dispatch exports are not present")

    summary = pd.read_csv(summary_path)
    schedules = pd.read_csv(schedule_path)
    assert SUMMARY_COLUMNS <= set(summary.columns)
    assert SCHEDULE_COLUMNS <= set(schedules.columns)
    assert "label" not in schedules
    assert not summary.duplicated(["scenario", "method"]).any()

    labels_path = ROOT / "results" / f"{split}.csv"
    labels = (
        pd.read_csv(labels_path).set_index("vehicle_id")["label"]
        if labels_path.exists()
        else None
    )

    for row in summary.itertuples(index=False):
        s = schedules[
            (schedules.scenario == row.scenario) & (schedules.method == row.method)
        ]
        assert len(s) == row.scheduled
        assert s.vehicle_id.is_unique
        assert s.day.between(1, 5).all()
        assert s.start.between(8, 16, inclusive="left").all()
        assert s.end.between(8, 16).all()
        assert (s.end > s.start).all()
        assert (s.end - s.start == s.hours).all()
        assert (s.skill >= s.job.map({"A": 1, "B": 2, "C": 3})).all()
        assert s.job.isin(["A", "B", "C"]).all()
        assert s.tech.nunique() <= row.staff
        assert s.bay.nunique() <= row.bays
        assert s.part_a.sum() <= row.stock_a
        assert s.part_b.sum() <= row.stock_b
        assert s.spend.sum() <= row.budget + 1e-8
        assert (s.part_a.sum(), s.part_b.sum()) == pytest.approx(
            (row.used_a, row.used_b)
        )
        assert s.hours.sum() == pytest.approx(row.hours)
        assert s.spend.sum() == pytest.approx(row.spend)
        assert s.discounted_gain.sum() == pytest.approx(row.objective)

        for resource in ("tech", "bay"):
            ordered = s.sort_values([resource, "day", "start", "end"])
            for _, group in ordered.groupby([resource, "day"]):
                assert (
                    group.start.iloc[1:].to_numpy() >= group.end.iloc[:-1].to_numpy()
                ).all()

        if labels is not None:
            expected_hits = int(s.vehicle_id.map(labels).ge(3).sum())
            assert row.hits == expected_hits
            gains = s.vehicle_id.map(labels).map(
                {0: -10, 1: 191, 2: 292, 3: 393, 4: 500}
            )
            assert row.realized == pytest.approx(
                (gains * row.discount ** (s.day - 1)).sum()
            )

    pivot = summary.pivot(index="scenario", columns="method", values="objective")
    if {"milp", "greedy", "density"} <= set(pivot.columns):
        assert pivot[["greedy", "density"]].le(pivot.milp + 1e-4, axis=0).all().all()
