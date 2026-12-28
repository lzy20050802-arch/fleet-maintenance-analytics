import numpy as np
import pandas as pd
import pytest

from src.policy import COST, labels, select


def test_cost_difference():
    assert isinstance(COST, np.ndarray)
    assert COST.shape == (5, 5)
    np.testing.assert_array_equal(COST[:, 0] - COST[:, 4], [-10, 191, 292, 393, 500])


def test_event_label_boundaries():
    delta = np.array([-1, 0, 5.99, 6, 11.99, 12, 23.99, 24, 47.99, 48, 100])
    result = labels(delta, np.ones(len(delta), dtype=int))
    assert isinstance(result, np.ndarray)
    assert np.issubdtype(result.dtype, np.integer)
    np.testing.assert_array_equal(result, [-1, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0])


def test_censored_label_boundaries():
    delta = np.array([-1, 0, 6, 12, 24, 47.99, 48, 100])
    np.testing.assert_array_equal(
        labels(delta, np.zeros(len(delta), dtype=int)), [-1, -1, -1, -1, -1, -1, 0, 0]
    )


@pytest.fixture
def predictions():
    return pd.DataFrame(
        {
            "vehicle_id": ["B", "A", "C", "D"],
            "p0": [0.0, 0.0, 0.4, 1.0],
            "p1": [0.0, 0.0, 0.0, 0.0],
            "p2": [0.0, 0.0, 0.0, 0.0],
            "p3": [1.0, 1.0, 0.0, 0.0],
            "p4": [0.0, 0.0, 0.6, 0.0],
        }
    )


def test_risk_ranking_and_ties(predictions):
    result = select(predictions, "risk", 2)
    assert isinstance(result, pd.DataFrame)
    assert result.vehicle_id.tolist() == ["A", "B"]


def test_cost_ranking_and_ties(predictions):
    result = select(predictions, "cost", 3)
    assert result.vehicle_id.tolist() == ["A", "B", "C"]


def test_strategies_differ(predictions):
    # C has lower risk but greater expected savings than a vehicle in class 3.
    predictions.loc[predictions.vehicle_id.isin(["A", "B"]), ["p0", "p3"]] = [
        0.35,
        0.65,
    ]
    predictions.loc[predictions.vehicle_id == "C", ["p0", "p4"]] = [0.2, 0.8]
    predictions.loc[predictions.vehicle_id == "C", "p3"] = 0.0
    # Use a class-2 mixture to make the cost ordering differ from risk.
    predictions.loc[predictions.vehicle_id.isin(["A", "B"]), ["p0", "p2", "p3"]] = [
        0.0,
        0.35,
        0.65,
    ]
    predictions.loc[predictions.vehicle_id == "C", ["p0", "p2", "p4"]] = [0.0, 0.4, 0.6]
    assert select(predictions, "risk", 1).vehicle_id.tolist() == ["A"]
    assert select(predictions, "cost", 1).vehicle_id.tolist() == ["C"]


def test_negative_savings_excluded(predictions):
    assert "D" not in select(predictions, "cost", 10).vehicle_id.tolist()


@pytest.mark.parametrize("method", ["risk", "cost"])
def test_zero_capacity(predictions, method):
    result = select(predictions, method, 0)
    assert isinstance(result, pd.DataFrame)
    assert result.empty
