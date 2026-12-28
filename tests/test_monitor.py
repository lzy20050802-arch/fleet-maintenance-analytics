import numpy as np
import pandas as pd
import pytest

from src.monitor import monitor


def batch(n=250):
    x = np.linspace(0, 1, n)
    return pd.DataFrame(
        {
            "vehicle_id": np.arange(1, n + 1),
            "risk": x,
            "n_obs": 50 + x * 20,
            "time_step": 100 + x * 80,
            "missing": x * 0.4,
        }
    )


def test_identical_distribution_has_zero_psi():
    ref = batch()
    result = monitor(ref.copy(), ref)
    assert result["performance"] is None
    assert all(
        m["psi"] == pytest.approx(0) and m["flag"] == "ok" for m in result["metrics"]
    )


def test_large_shift_flags_review():
    ref = batch()
    shifted = ref.copy()
    shifted["risk"] = 1.0
    risk = next(m for m in monitor(shifted, ref)["metrics"] if m["field"] == "risk")
    assert risk["psi"] >= 0.2
    assert risk["flag"] == "review"


def test_small_unlabelled_batch():
    ref = batch()
    result = monitor(ref.head(12), ref)
    assert result["vehicles"] == 12
    assert result["performance"] is None
    assert all(m["flag"] == "small_batch" for m in result["metrics"])


def test_partial_labels_rejected():
    ref = batch()
    current = ref.copy()
    current["label"] = 3.0
    current.loc[0, "label"] = np.nan
    with pytest.raises(ValueError, match="complete labels"):
        monitor(current, ref)


def test_constant_class_has_no_average_precision():
    ref = batch()
    current = ref.assign(label=0)
    performance = monitor(current, ref)["performance"]
    assert performance["urgent"] == 0
    assert performance["hits"] == 0
    assert performance["ap"] is None
    assert performance["brier"] == pytest.approx(np.mean(current.risk**2))


def test_duplicate_vehicle_rejected():
    ref = batch()
    current = ref.copy()
    current.loc[1, "vehicle_id"] = current.loc[0, "vehicle_id"]
    with pytest.raises(ValueError, match="one record per vehicle"):
        monitor(current, ref)
