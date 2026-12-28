import duckdb
import numpy as np
import pandas as pd

from src.features import engineer
from src.v2 import dynamics, sample, urgent_labels

FIELDS = ["666_0", "171_0", "1_0", "1_1"]


def readings(vehicle, times):
    t = np.asarray(times)
    return pd.DataFrame(
        {
            "vehicle_id": vehicle,
            "time_step": t,
            "666_0": 2 * t + 1,
            "171_0": 3 * t + 2,
            "1_0": 4 * t + 3,
            "1_1": 2 * t + 4,
        }
    )


def features(raw):
    with duckdb.connect() as db:
        x = engineer(raw, db)
    return pd.concat([x, dynamics(x, FIELDS)], axis=1)


def test_dynamics_uses_only_past_readings():
    old = readings(1, np.arange(0, 12, 2))
    before = features(old)
    extended = pd.concat(
        [old, readings(1, [12, 14]), readings(2, [0, 3, 6, 9])], ignore_index=True
    )
    after = features(extended)
    pd.testing.assert_frame_equal(
        before, after.loc[after.vehicle_id == 1].iloc[: len(old)].reset_index(drop=True)
    )


def test_sample_pool_and_endpoints():
    raw = pd.concat(
        [
            readings(1, np.arange(0, 42, 2)),
            readings(2, np.arange(0, 32, 2)),
            readings(3, [0, 2, 4]),
        ],
        ignore_index=True,
    )
    with duckdb.connect() as db:
        x = engineer(raw, db)
    tte = pd.DataFrame(
        {"length_of_study_time_step": [40, 30, 5], "in_study_repair": [1, 0, 0]},
        index=pd.Index([1, 2, 3], name="vehicle_id"),
    )
    kept, _ = sample(x, tte, np.random.default_rng(42))
    info = tte.loc[x.vehicle_id]
    labels = urgent_labels(
        info.length_of_study_time_step.to_numpy() - x.time_step.to_numpy(),
        info.in_study_repair.to_numpy(),
    )
    pool = kept[kept.pool]
    np.testing.assert_array_equal(
        np.sort(pool.index[pool.target == 1]), np.flatnonzero(labels == 1)
    )
    np.testing.assert_allclose(
        pool.sample_weight.groupby(x.loc[pool.index, "vehicle_id"]).sum(), 1
    )
    assert set(x.loc[pool.index, "vehicle_id"]) == {1, 2}
    endpoints = kept[kept.endpoint]
    assert x.loc[endpoints.index, "vehicle_id"].value_counts().to_dict() == {1: 1, 2: 1}
    assert (labels[pool.index] >= 0).all()
