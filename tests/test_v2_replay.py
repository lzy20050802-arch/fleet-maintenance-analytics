import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.policy import COST
from src.tune import digest
from src.v2 import CACHE, ID, OUT, rank_top

pytestmark = pytest.mark.skipif(
    not (OUT / "test_scores.csv").exists(), reason="requires stage 2 replay"
)


@pytest.mark.parametrize("split", ["validation", "test"])
def test_replay(split):
    df = pd.read_csv(OUT / f"{split}_scores.csv")
    base = pd.read_csv(f"results/{split}.csv")
    assert set(df.vehicle_id) == set(base.vehicle_id)
    assert set(df.vehicle_id).isdisjoint(pd.read_csv(OUT / "groups.csv").vehicle_id)
    assert df.vehicle_id.is_unique and df.v2.between(0, 1).all()
    merged = df.merge(base, on=ID, validate="1:1")
    np.testing.assert_allclose(merged.v1, merged.p3 + merged.p4)
    np.testing.assert_array_equal(merged.label_x, merged.label_y)
    t = pd.read_csv(OUT / "capacity.csv")
    for row in t[t.split == split].itertuples():
        top = rank_top(df, row.model, row.k)
        assert row.hits == (top.label >= 3).sum()
        actions = np.where(df.vehicle_id.isin(top.vehicle_id), 4, 0)
        assert row.cost == COST[df.label, actions].sum()


def test_review_export_and_decision():
    df = pd.read_csv(OUT / "test_scores.csv")
    export = pd.read_csv(OUT / "review50.csv")
    assert list(export) == ["rank", "vehicle_id", "v2", "reason_v2"]
    assert export.vehicle_id.tolist() == rank_top(df, "v2", 50).vehicle_id.tolist()
    assert not set(df.vehicle_id) & set(
        pd.read_csv(OUT / "validation_scores.csv").vehicle_id
    )
    limits = pd.read_csv(OUT / "intervals.csv", index_col=0)
    ci = pd.read_csv(OUT / "bootstrap.csv", index_col=0)
    np.testing.assert_allclose(limits.loc["hits50"], ci.loc["v2_hits_minus_v1"])
    np.testing.assert_allclose(
        limits.loc["cost_reduction50"], ci.loc["v1_cost_minus_v2"]
    )
    path = CACHE / "locked.joblib"
    if path.exists():
        assert (
            digest(path) == json.loads((OUT / "lock.json").read_text())["model_sha256"]
        )


def test_dashboard_comparison():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(
        str(Path("dashboard/app.py").resolve()), default_timeout=40
    ).run()
    assert not app.exception
    assert any("V2" in t.label for t in app.tabs)
    for k in (50, 200):
        app.sidebar.number_input[1].set_value(k).run()
        assert not app.exception
        table = pd.read_csv(OUT / "capacity.csv")
        expected = table[(table.split == "test") & (table.k == k)].set_index("model")
        metric = {m.label: m.value for m in app.metric}
        for model in ["v1", "v2"]:
            assert (
                int(metric[model.upper() + " 紧急命中"]) == expected.loc[model, "hits"]
            )
