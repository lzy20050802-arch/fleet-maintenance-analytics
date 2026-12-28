"""Locked v1 vs v2 replay on the same vehicle batches, with paired uncertainty."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from .policy import COST, GAIN
from .tune import digest, margin, proba
from .v2 import CACHE, ID, META, OUT, SEED, build, rank_top


def infer(bundle, df):
    scores = []
    effects = pd.DataFrame(index=df.index)
    for model in bundle["models"]:
        z = margin(model, df)
        cols = model.feature_name_
        assert not set(cols) & set(META)
        raw = model.predict(df[cols], pred_contrib=True)
        np.testing.assert_allclose(raw.sum(axis=1), z, atol=1e-6)
        contrib = pd.DataFrame(raw[:, :-1], columns=cols, index=df.index)
        effects = contrib if effects.empty else effects.add(contrib, fill_value=0)
        scores.append(z)
    effects = effects / len(scores)
    effects.abs().mean().sort_values(ascending=False).rename("mean_abs_shap").to_csv(
        OUT / "importance.csv", index_label="feature"
    )
    out = df[[ID]].copy()
    out["v2"] = proba(bundle["cal"], np.mean(scores, axis=0))
    out["reason_v2"] = [
        " / ".join(
            f"{effects.columns[j]} {row[j]:+.3f}" for j in np.argsort(-abs(row))[:3]
        )
        for row in effects.to_numpy()
    ]
    return out


def compare(df, split):
    y = df.label.to_numpy(dtype=int)
    base = COST[y, 0].sum()
    n = int((y >= 3).sum())
    rows = []
    for key in ["v1", "v2"]:
        ordered = rank_top(df, key, len(df))
        ap = average_precision_score(y >= 3, df[key])
        brier = brier_score_loss(y >= 3, df[key])
        for k in range(10, 201, 10):
            a = ordered.head(k).label.to_numpy(dtype=int)
            h = int((a >= 3).sum())
            rows.append(
                {
                    "split": split,
                    "model": key,
                    "k": k,
                    "hits": h,
                    "missed": n - h,
                    "false_alerts": k - h,
                    "missed4": int((y == 4).sum() - (a == 4).sum()),
                    "precision": h / k,
                    "recall": h / n,
                    "cost": int(base - GAIN[a].sum()),
                    "AP": ap,
                    "brier": brier,
                    "expected_urgent": df[key].sum(),
                    "actual_urgent": n,
                }
            )
    return pd.DataFrame(rows)


def paired(df, k=50, draws=2000):
    """Paired bootstrap with replacement. Each copy consumes one slot."""
    rng = np.random.default_rng(SEED)
    y = df.label.to_numpy(dtype=int)
    ids = df[ID].to_numpy()
    s = df[["v1", "v2"]].to_numpy().T
    samples = []
    for _ in range(draws):
        pick = rng.integers(0, len(y), len(y))
        a, b = [y[pick[np.lexsort((ids[pick], -v[pick]))[:k]]] for v in s]
        samples.append([(b >= 3).sum() - (a >= 3).sum(), GAIN[b].sum() - GAIN[a].sum()])
    ci = np.quantile(samples, [0.025, 0.975], axis=0).T
    return pd.DataFrame(
        ci, index=["v2_hits_minus_v1", "v1_cost_minus_v2"], columns=["low", "high"]
    )


def replay():
    lock = json.loads((OUT / "lock.json").read_text(encoding="utf8"))
    path = CACHE / "locked.joblib"
    if digest(path) != lock["model_sha256"]:
        raise ValueError("Model differs from lock")
    bundle = joblib.load(path)
    assert bundle["names"] == lock["selected"]
    seen = set(pd.read_csv(OUT / "groups.csv")[ID])
    tables = []
    for split in ["validation", "test"]:
        data = (
            pd.read_parquet(CACHE / "validation.parquet")
            if split == "validation"
            else build(split)
        )
        assert seen.isdisjoint(data[ID])
        seen.update(data[ID])
        pred = infer(bundle, data)
        baseline = pd.read_csv(
            f"results/{split}.csv", usecols=[ID, "label", "risk"]
        ).rename(columns={"risk": "v1"})
        d = pred.merge(baseline, on=ID, validate="1:1")
        assert len(d) == len(pred) == len(baseline) and d.label.isin(range(5)).all()
        assert np.isfinite(d[["v1", "v2"]]).all().all()
        d.to_csv(OUT / f"{split}_scores.csv", index=False)
        tables.append(compare(d, split))
    t = pd.concat(tables, ignore_index=True)
    t.to_csv(OUT / "capacity.csv", index=False)
    ci = paired(d)
    ci.to_csv(OUT / "bootstrap.csv")
    sel = rank_top(d, "v2", 50)[[ID, "v2", "reason_v2"]].copy()
    sel.insert(0, "rank", range(1, 51))
    sel.to_csv(OUT / "review50.csv", index=False, encoding="utf-8-sig")
    print(t[t.k == 50].to_string(index=False), flush=True)
    print(ci, flush=True)


if __name__ == "__main__":
    replay()
