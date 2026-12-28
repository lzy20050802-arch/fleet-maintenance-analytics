from itertools import product

import numpy as np
import pandas as pd
import pytest

from src.dispatch import validate
from src.workshop import candidates, scenarios, solve


def tiny():
    c = next(scenarios())
    c.update(
        days=2,
        bays=1,
        shift_hours=5,
        limit=4,
        budget=440,
        stock_a=3,
        stock_b=2,
        staff=[{"tech": "T", "skill": 3, "days": [1, 2]}],
    )
    jobs = pd.DataFrame(
        {
            "vehicle_id": [10, 11, 12, 13, 14],
            "job": list("AABBC"),
            "gain": [32.0, 40.0, 50.0, 51.0, 75.0],
            "risk": [0.1, 0.2, 0.3, 0.4, 0.5],
        }
    )
    return c, jobs


@pytest.mark.parametrize("discount", [1.0, 0.75, 0.2])
def test_milp_matches_exhaustive_search(discount):
    c, q = tiny()
    c["discount"] = discount
    plan, info = solve(q, c)
    validate(plan, c, q)
    best = 0.0
    # Independently enumerate skip / first day / second day for every vehicle.
    for days in product([0, 1, 2], repeat=len(q)):
        if sum(d > 0 for d in days) > c["limit"]:
            continue
        jobs = [(d, c["jobs"][j]) for d, j in zip(days, q.job) if d]
        if any(sum(j["hours"] for d, j in jobs if d == i) > 5 for i in (1, 2)):
            continue
        if sum(j["spend"] for _, j in jobs) > 440:
            continue
        if (
            sum(j["part_a"] for _, j in jobs) > 3
            or sum(j["part_b"] for _, j in jobs) > 2
        ):
            continue
        best = max(
            best, sum(g * discount ** (d - 1) for g, d in zip(q.gain, days) if d)
        )
    assert info["status"] == "optimal"
    assert best == pytest.approx(plan.discounted_gain.sum())
    assert best == pytest.approx(info["bound"])


@pytest.mark.parametrize("key", ["bays", "budget", "limit"])
def test_no_resources(key):
    c, q = tiny()
    c[key] = 0
    p, _ = solve(q, c)
    assert p.empty


def test_skill_and_absence():
    c, q = tiny()
    c["staff"] = [{"tech": "T1", "skill": 1, "days": [2]}]
    p, _ = solve(q, c)
    assert set(p.job) == {"A"} and set(p.day) == {2}
    p.loc[p.index[0], "day"] = 1
    with pytest.raises(ValueError):
        validate(p, c, q)


def test_id_mapping_stable_and_outcome_blind():
    c, _ = tiny()
    a = pd.read_csv("results/test.csv", nrows=100)
    b = a.sample(frac=1, random_state=2).assign(label=4, risk=1, cost=-999)
    pd.testing.assert_frame_equal(candidates(a, c), candidates(b, c))
    assert "label" not in candidates(a, c)
    with pytest.raises(ValueError):
        candidates(a.assign(p2=np.nan), c)
    with pytest.raises(ValueError):
        candidates(pd.concat([a, a]), c)


def test_dashboard_dispatch():
    from streamlit.testing.v1 import AppTest

    from src.workshop import ROOT

    app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=45).run()
    assert not app.exception
    assert any(t.label == "V3 多日排程" for t in app.tabs)
    for i in [0, 1]:
        if i:
            app.selectbox(key="dispatch_scenario_test").select_index(6)
            app.run()
        assert not app.exception
        assert (
            next(m.value for m in app.metric if m.label == "紧急命中")
            == ["6 / 44", "7 / 50"][i]
        )


def test_example_interface():
    from streamlit.testing.v1 import AppTest

    from src.workshop import ROOT

    app = AppTest.from_file(
        str(ROOT / "dashboard/planner.py"), default_timeout=40
    ).run()
    app.button(key="make_plan").click().run()
    assert not app.exception and not app.error
    assert app.metric[0].value == "15 / 28"
    app.number_input[0].set_value(0).run()
    assert len(app.metric) == 0
    app.button(key="make_plan").click().run()
    assert not app.exception and app.metric[0].value == "0 / 28"
