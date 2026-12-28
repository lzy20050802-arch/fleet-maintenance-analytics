import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_deployment_parity():
    df = pd.read_csv(ROOT / "results/portable_check.csv")
    assert df.vehicles.sum() == 10091 and df.max_abs_error.max() < 1e-9
    meta = json.loads((ROOT / "models/v1.json").read_text())
    assert len(meta["sensors"]) == 105 and len(meta["features"]) == 256


def test_monitoring_replay():
    data = json.loads((ROOT / "results/monitor.json").read_text())
    assert data["replay"]["vehicles"] == 5045
    assert data["replay"]["performance"]["urgent"] == 101
    assert data["replay"]["performance"]["hits"] == 7
    assert all(m["psi"] == pytest.approx(0) for m in data["baseline"]["metrics"])


@pytest.mark.parametrize("split", ["test", "validation"])
def test_repeated_schedules(split):
    df = pd.read_csv(ROOT / "results/v3" / split / "stress.csv")
    assert len(df) == 180 and df.seed.nunique() == 30
    assert not df.duplicated(["seed", "scenario", "method"]).any()
    scores = df.pivot(index=["seed", "scenario"], columns="method", values="objective")
    assert (scores.milp + 1e-4 >= scores[["density", "greedy"]].max(axis=1)).all()
    opt = df[df.method == "milp"]
    np.testing.assert_allclose(opt.objective, opt.bound, rtol=1e-6)
