import numpy as np
import pandas as pd
import pytest

from src.v2 import rank_top, split_vehicles, urgent_labels


def test_urgent_labels_boundaries():
    delta = np.array([-2, -1, 0, 11, 0, 11, 12, 12, 30])
    event = np.array([0, 1, 1, 1, 0, 0, 0, 1, 1])
    labels = urgent_labels(delta, event)
    np.testing.assert_array_equal(labels, [-1, -1, 1, 1, -1, -1, 0, 0, 0])
    assert np.issubdtype(labels.dtype, np.integer)


def test_rank_top_orders_ties_by_vehicle_id():
    df = pd.DataFrame({"vehicle_id": [4, 3, 1, 2], "risk": [0.8, 0.9, 0.9, 0.2]})
    assert rank_top(df, "risk", 2)["vehicle_id"].tolist() == [1, 3]
    assert rank_top(df, "risk", 0).empty


@pytest.mark.parametrize(
    "ids,scores,k",
    [
        ([1, 1], [0.1, 0.2], 1),
        ([1, 2], [0.1, np.nan], 1),
        ([1, 2], [np.inf, 0.2], 1),
        ([1, 2], [0.1, 0.2], -1),
    ],
)
def test_rank_top_rejects_invalid_inputs(ids, scores, k):
    df = pd.DataFrame({"vehicle_id": ids, "risk": scores})
    with pytest.raises(ValueError):
        rank_top(df, "risk", k)


def test_split_vehicles_is_disjoint_and_order_independent():
    ids = np.arange(5000)
    groups = split_vehicles(ids)
    shuffled = split_vehicles(np.random.default_rng(42).permutation(ids))
    assert set(groups) == set(shuffled) == {"fit", "cal", "select"}
    assert all(len(group) > 0 for group in groups.values())
    combined = np.concatenate(list(groups.values()))
    np.testing.assert_array_equal(np.sort(combined), ids)
    for key in groups:
        np.testing.assert_array_equal(np.sort(groups[key]), np.sort(shuffled[key]))
