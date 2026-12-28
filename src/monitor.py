"""Batch shift and optional outcome metrics. No updating or fitting."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["risk", "n_obs", "time_step", "missing"]


def drift(ref, current, field):
    baseline = ref[field].to_numpy(float)
    sample = current[field].to_numpy(float)
    if not np.isfinite(sample).all():
        raise ValueError("Missing values in monitoring batch")
    cuts = np.unique(np.quantile(baseline, np.arange(1, 10) / 10))
    if field == "missing":
        cuts = np.array([0, 0.1, 0.3])

    # Include equality in the lower bin and smooth empty cells.
    def distribution(x):
        counts = np.bincount(
            np.searchsorted(cuts, x, side="left"), minlength=len(cuts) + 1
        )
        return (counts + 0.5) / (len(x) + 0.5 * len(counts))

    p, q = distribution(baseline), distribution(sample)
    psi = float(np.sum((q - p) * np.log(q / p)))
    return {
        "field": field,
        "reference_mean": float(baseline.mean()),
        "current_mean": float(sample.mean()),
        "psi": psi,
        "flag": "small_batch"
        if len(sample) < 200
        else "review"
        if psi >= 0.2
        else "ok",
    }


def monitor(batch, ref=None):
    if ref is None:
        ref = pd.read_csv(ROOT / "results/validation.csv", usecols=FIELDS)
    if not batch.vehicle_id.is_unique or batch.empty:
        raise ValueError("Need one record per vehicle")
    rows = [drift(ref, batch, f) for f in FIELDS]
    response = {"vehicles": len(batch), "metrics": rows, "performance": None}
    if "label" in batch and batch.label.notna().any():
        if not batch.label.isin(range(5)).all():
            raise ValueError("Supply complete labels or omit all labels")
        truth = batch.label >= 3
        k = min(50, len(batch))
        top = batch.sort_values(["risk", "vehicle_id"], ascending=[False, True]).head(k)
        response["performance"] = {
            "urgent": int(truth.sum()),
            "predicted": float(batch.risk.sum()),
            "k": k,
            "hits": int((top.label >= 3).sum()),
            "ap": float(average_precision_score(truth, batch.risk))
            if truth.nunique() > 1
            else None,
            "brier": float(
                brier_score_loss(truth.astype(int), batch.risk, pos_label=1)
            ),
        }
    return response


def generate():
    ref = pd.read_csv(ROOT / "results/validation.csv")
    current = pd.read_csv(ROOT / "results/test.csv")
    data = {
        "reference": "validation",
        "comparison": "test",
        "baseline": monitor(ref, ref),
        "replay": monitor(current, ref),
    }
    (ROOT / "results/monitor.json").write_text(
        json.dumps(data, indent=2, allow_nan=False), encoding="utf8"
    )
    return data


if __name__ == "__main__":
    generate()
