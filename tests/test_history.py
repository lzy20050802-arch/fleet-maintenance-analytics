import duckdb
import pandas as pd

from src.features import engineer


def test_future_and_other_vehicles_cannot_change_past():
    raw = pd.DataFrame(
        {
            "vehicle_id": [1, 1, 1, 2],
            "time_step": [1.0, 3.0, 4.0, 2.0],
            "171_0": [10.0, 14.0, 0.0, 999.0],
            "167_0": [1.0, 2.0, 0.0, 1.0],
            "167_1": [3.0, 2.0, 0.0, 4.0],
        }
    )
    with duckdb.connect() as db:
        a = engineer(raw, db)
        b = engineer(raw.iloc[:2], db)
    pd.testing.assert_frame_equal(a.iloc[:2], b)
    assert a.loc[1, "rate_171_0"] == 2 and a.loc[0, "share_167_0"] == 0.25
    assert a.loc[2, "resets"] == 1 and pd.isna(a.loc[2, "rate_171_0"])
    assert a.loc[3, "n_obs"] == 1 and pd.isna(a.loc[3, "gap"])
