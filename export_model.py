"""Export only the locked V1 LightGBM + calibration for portable CPU prediction."""

import hashlib
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import softmax

from src.policy import P


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    dest = Path("models")
    dest.mkdir(exist_ok=True)
    src = Path("data/models.joblib")
    lock = json.loads(Path("results/lock.json").read_text())
    if digest(src) != lock["model_sha256"]:
        raise ValueError("Local training artifact differs from lock")
    bundle = joblib.load(src)
    cal = bundle["cal"]
    if list(cal.classes_) != list(range(5)):
        raise ValueError("Class order mismatch")
    path = dest / "v1.txt"
    bundle["main"].booster_.save_model(str(path))
    booster = lgb.Booster(model_file=str(path))
    sensor_names = pq.read_schema("data/validation_operational_readouts.parquet").names[
        2:
    ]
    meta = {
        "model": "fleetcare-v1",
        "sha256": digest(path),
        "coef": cal.coef_.tolist(),
        "intercept": cal.intercept_.tolist(),
        "sensors": sensor_names,
        "features": booster.feature_name(),
        "specs": [f"Spec_{i}" for i in range(8)],
    }
    (dest / "v1.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    checks = []
    for split in ["validation", "test"]:
        d = pd.read_parquet(f"data/{split}_features.parquet")
        original = (
            pd.read_csv(f"results/{split}.csv")
            .set_index("vehicle_id")
            .loc[d.vehicle_id]
        )
        z = booster.predict(d[meta["features"]], raw_score=True, num_threads=3)
        pred = softmax(z @ cal.coef_.T + cal.intercept_, axis=1)
        error = np.abs(pred - original[P].to_numpy()).max()
        assert error < 1e-9
        checks.append({"split": split, "vehicles": len(d), "max_abs_error": error})
    pd.DataFrame(checks).to_csv("results/portable_check.csv", index=False)
    # A tiny, complete set of public validation histories, without outcomes.
    valid = pd.read_csv("results/validation.csv").sort_values("vehicle_id")
    chosen = valid[valid.n_obs.between(3, 10)].head(5).vehicle_id.tolist()
    raw = pd.read_parquet(
        "data/validation_operational_readouts.parquet",
        filters=[("vehicle_id", "in", chosen)],
    )
    specs = pd.read_csv("data/raw/validation_specifications.csv").set_index(
        "vehicle_id"
    )
    vehicles = []
    for vid, rows in raw.groupby("vehicle_id"):
        observations = json.loads(
            rows.sort_values("time_step")
            .drop(columns="vehicle_id")
            .to_json(orient="records", double_precision=15)
        )
        vehicles.append(
            {
                "vehicle_id": int(vid),
                "specs": {k: int(v[3:]) for k, v in specs.loc[vid].items()},
                "readings": observations,
            }
        )
    Path("examples/predict.json").write_text(
        json.dumps({"vehicles": vehicles}, indent=2), encoding="utf8"
    )
    print(checks)


if __name__ == "__main__":
    main()
