from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.policy import COST, P, select


@pytest.mark.parametrize("split,n", [("validation", 5046), ("test", 5045)])
def test_outputs(split, n):
    file = Path(f"results/{split}.csv")
    if not file.exists():
        pytest.skip("run.py must complete first")
    d = pd.read_csv(file)
    assert len(d) == n and d.vehicle_id.nunique() == n
    assert d[P].ge(0).all().all()
    np.testing.assert_allclose(d[P].sum(axis=1), 1)
    capacity = pd.read_csv(f"results/{split}_capacity.csv")
    for method in ["risk", "cost"]:
        a = select(d, method, 50)
        row = capacity.query("method==@method and k==50").iloc[0]
        assert len(a) <= 50 and row.hits == (a.label >= 3).sum()
        actions = np.where(d.vehicle_id.isin(a.vehicle_id), 4, 0)
        assert row.cost == COST[d.label, actions].sum()
    if split == "validation":
        assert (d.label >= 3).sum() == 106
    else:
        assert Path("results/lock.json").exists()
        assert not set(d.vehicle_id) & set(
            pd.read_csv("results/validation.csv").vehicle_id
        )
