import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.policy import P
from src.serving import Predictor

ROOT = Path(__file__).resolve().parents[1]


def test_raw_histories_match_frozen_predictions():
    model = Predictor()
    x = json.loads((ROOT / "examples/predict.json").read_text())["vehicles"]
    for vehicle in x:
        vehicle["readings"].reverse()
    a = pd.DataFrame(model.predict(x)).set_index("vehicle_id")
    baseline = (
        pd.read_csv(ROOT / "results/validation.csv")
        .set_index("vehicle_id")
        .loc[a.index]
    )
    np.testing.assert_allclose(a[P], baseline[P], atol=1e-9)
    with pytest.raises(ValueError):
        model.predict([x[0], x[0]])
    x[0]["readings"].append(x[0]["readings"][0])
    with pytest.raises(ValueError):
        model.predict(x)
