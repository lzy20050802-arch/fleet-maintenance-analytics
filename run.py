"""From raw CSV to locked evaluation. Run from repository root."""

import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "4"
import hashlib
import json
import sys

import joblib
import pandas as pd

from src.audit import survival
from src.evaluate import score, sensitivity
from src.features import RAW, prepare
from src.model import fit, predict
from src.quality import quality
from src.report import report


def features(split):
    path = Path(f"data/{split}_features.parquet")
    if "--resume" in sys.argv and path.exists():
        return pd.read_parquet(path)
    return prepare(split)


def evaluate(split, model):
    x = features(split)
    preds = predict(model, x)
    assert preds.vehicle_id.is_unique
    truth = pd.read_csv(RAW / f"{split}_labels.csv").rename(
        columns={"class_label": "label"}
    )
    assert len(preds) == len(truth) and set(preds.vehicle_id) == set(truth.vehicle_id)
    d = preds.merge(truth, on="vehicle_id", validate="1:1")
    assert d.label.isin(range(5)).all()
    if split == "validation":
        assert (d.label >= 3).sum() == 106
    return d, score(d, split)


if __name__ == "__main__":
    for name in ["results", "reports"]:
        Path(name).mkdir(exist_ok=True)
    survival()
    train = features("train")
    train.label.value_counts().sort_index().to_csv("results/train_labels.csv")
    path = Path("data/models.joblib")
    models = (
        joblib.load(path) if "--resume" in sys.argv and path.exists() else fit(train)
    )
    val, table = evaluate("validation", models)
    # Fixed primary policy. The validation comparison does not use test labels.
    lock = {
        "primary": "risk",
        "alternative": "cost",
        "quota": 50,
        "seed": 42,
        "model_sha256": hashlib.file_digest(path.open("rb"), "sha256").hexdigest(),
        "validation_hits": int(table.query("method=='risk' and k==50").hits.iloc[0]),
    }
    Path("results/lock.json").write_text(json.dumps(lock, indent=2))
    assert set(train.vehicle_id).isdisjoint(val.vehicle_id)
    test, table = evaluate("test", models)
    assert set(test.vehicle_id).isdisjoint(set(train.vehicle_id) | set(val.vehicle_id))
    sensitivity(test)
    report(test, table)
    quality()

    from src.overview import overview

    overview()
