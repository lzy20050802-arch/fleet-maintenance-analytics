"""Read-only, native LightGBM inference on complete, per-vehicle histories."""

import hashlib
import json
from pathlib import Path
from threading import Lock

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import softmax

from .features import engineer
from .policy import P

ROOT = Path(__file__).resolve().parents[1]


class Predictor:
    def __init__(self, folder=ROOT / "models"):
        self.meta = json.loads((folder / "v1.json").read_text(encoding="utf8"))
        path = folder / "v1.txt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.meta["sha256"]:
            raise ValueError("Model checksum failed")
        self.model = lgb.Booster(model_file=str(path))
        self.lock = Lock()
        if self.model.feature_name() != self.meta["features"]:
            raise ValueError("Incompatible feature schema")

    def predict(self, vehicles):
        ids = [v["vehicle_id"] for v in vehicles]
        if (
            len(ids) != len(set(ids))
            or sum(len(v["readings"]) for v in vehicles) > 5000
        ):
            raise ValueError("Duplicate vehicle or more than 5000 readings")
        fields = ["time_step", *self.meta["sensors"]]
        rows = []
        specs = []
        for v in vehicles:
            if set(v["specs"]) != set(self.meta["specs"]):
                raise ValueError("Expected Spec_0 to Spec_7")
            specs.append(dict(vehicle_id=v["vehicle_id"], **v["specs"]))
            for row in v["readings"]:
                if (
                    set(row) != set(fields)
                    or row["time_step"] is None
                    or row["time_step"] < 0
                ):
                    raise ValueError(
                        "Invalid sensor columns or time_step. See /v1/schema"
                    )
                if all(row[f] is None for f in fields[1:]):
                    raise ValueError("Entirely missing sensor row")
                rows.append([v["vehicle_id"], *(row[k] for k in fields)])
        raw = pd.DataFrame(rows, columns=["vehicle_id", *fields])
        if raw.duplicated(["vehicle_id", "time_step"]).any():
            raise ValueError("Duplicate vehicle timestamp")
        raw = raw.astype(dict.fromkeys(fields, "float64"))
        with duckdb.connect(config={"threads": 1}) as db:
            x = engineer(raw, db).groupby("vehicle_id").tail(1).copy()
        x = x.astype(
            {c: "float32" for c in x.select_dtypes("float") if c != "time_step"}
        )
        x = (
            x.merge(pd.DataFrame(specs), on="vehicle_id", validate="1:1")
            .set_index("vehicle_id")
            .loc[ids]
        )
        features = x[self.meta["features"]]
        if np.isinf(features.to_numpy()).any():
            raise ValueError("Non-finite features")
        with self.lock:
            raw_scores = self.model.predict(features, raw_score=True, num_threads=2)
        p = softmax(
            raw_scores @ np.asarray(self.meta["coef"]).T
            + np.asarray(self.meta["intercept"]),
            axis=1,
        )
        result = x[["n_obs", "time_step", "missing"]].reset_index()
        result[P] = p
        result["risk"] = result.p3 + result.p4
        result["review"] = (result.n_obs < 3) | (result.missing > 0.30)
        return result.to_dict("records")
