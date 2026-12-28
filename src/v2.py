"""Stage 2. Vehicle-disjoint development and strictly historical dynamics."""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .features import RAW, engineer

SEED = 2027
OUT = Path("results/v2")
CACHE = Path("data/v2")
ID = "vehicle_id"
# These columns are for sampling and supervision only.
META = [ID, "target", "pool", "sample_weight", "endpoint", "last_window"]


def urgent_labels(delta, event):
    d = np.round(np.asarray(delta, dtype=float), 6)
    return np.where(d >= 12, 0, np.where((d >= 0) & (np.asarray(event) == 1), 1, -1))


def rank_top(df, score, k):
    if (
        k < 0
        or df[ID].isna().any()
        or df[ID].duplicated().any()
        or not np.isfinite(df[score]).all()
    ):
        raise ValueError(
            "Require finite scores, unique vehicles and nonnegative capacity"
        )
    return df.sort_values([score, ID], ascending=[False, True]).head(k)


def split_vehicles(ids):
    ids = np.sort(np.asarray(ids))
    if len(np.unique(ids)) != len(ids) or len(ids) < 10:
        raise ValueError("Need unique vehicle IDs")
    perm = np.random.default_rng(SEED).permutation(ids)
    return dict(
        zip(
            ["fit", "cal", "select"],
            np.split(perm, [int(0.70 * len(ids)), int(0.85 * len(ids))]),
        )
    )


def dynamics(x, fields):
    """Compute recent utilization, changes in bin mix and counter ratios within each vehicle."""
    g = x.groupby(ID, sort=False)
    out = {}
    singles = [
        c
        for c in fields
        if c.startswith(
            ("171_", "666_", "427_", "837_", "309_", "835_", "370_", "100_")
        )
    ]
    for c in singles:
        out["usage_" + c] = x[c] / x.time_step.where(x.time_step > 0)
        for divisor in ["666_0", "171_0"]:
            if divisor in fields and divisor != c:
                out["ratio_" + c + "_" + divisor] = x[c] / x[divisor].where(
                    x[divisor] > 0
                )
    for lag in (1, 4):
        dt = x.time_step - g.time_step.shift(lag)
        dt = dt.where(dt > 0)
        dif = x[fields] - g[fields].shift(lag)
        dif = dif.where(dif >= 0)
        tag = f"recent{lag}_"
        for c in singles:
            speed = dif[c] / dt
            if lag > 1:
                out[tag + c] = speed
            out[tag + "relative_" + c] = speed / out["usage_" + c].where(
                out["usage_" + c] > 0
            )
            if "666_0" in fields and c != "666_0":
                out[tag + "per666_" + c] = dif[c] / dif["666_0"].where(dif["666_0"] > 0)
        for key in sorted({c.split("_")[0] for c in fields if c not in singles}):
            cols = [c for c in fields if c.startswith(key + "_")]
            if len(cols) < 2:
                continue
            total = dif[cols].sum(axis=1, min_count=len(cols))
            mix = dif[cols].div(total.where(total > 0), axis=0)
            past = x[cols].div(x["sum_" + key].where(x["sum_" + key] > 0), axis=0)
            out[tag + "rate_" + key] = total / dt
            out[tag + "shift_" + key] = 0.5 * (mix - past).abs().sum(
                axis=1, min_count=len(cols)
            )
            out[tag + "center_" + key] = mix.to_numpy() @ np.linspace(0, 1, len(cols))
            out[tag + "peak_" + key] = mix.max(axis=1)
            if lag == 4:
                for c in cols:
                    out[tag + "mix_" + c] = mix[c]
    return pd.DataFrame(out, index=x.index).astype("float32")


def sample(x, tte, rng):
    e = tte.loc[x[ID]]
    delta = np.round(e.length_of_study_time_step.to_numpy() - x.time_step.to_numpy(), 6)
    event = e.in_study_repair.to_numpy()
    target = urgent_labels(delta, event)
    meta = x[[ID, "time_step"]].assign(target=target)
    eligible = meta[meta.target >= 0].copy()
    # Pseudo endpoints: one uniformly sampled reading from the final 60 eligible
    # time units. End-of-study information is used only for offline sampling.
    by = eligible.groupby(ID)
    eligible["last_window"] = by.time_step.transform("max") - eligible.time_step <= 60
    eligible["endpoint"] = False
    ids = (
        eligible[eligible.last_window]
        .sample(frac=1, random_state=rng)
        .drop_duplicates(ID)
        .index
    )
    eligible.loc[ids, "endpoint"] = True
    sizes = by.target.transform("size")
    negatives = sizes - by.target.transform("sum")
    # Keep all positives. Sample <=4 negatives without replacement per vehicle.
    # Inverse inclusion weights restore the equal-vehicle target distribution.
    eligible["sample_weight"] = (
        np.where(eligible.target == 1, 1, np.maximum(1, negatives / 4)) / sizes
    )
    neg = (
        eligible[eligible.target == 0]
        .sample(frac=1, random_state=rng)
        .groupby(ID)
        .head(4)
    )
    eligible["pool"] = (eligible.target == 1) | eligible.index.isin(neg.index)
    keep = eligible[eligible.pool | eligible.endpoint].drop(columns=[ID, "time_step"])
    stats = {
        "records": len(x),
        "uncertain": int((target < 0).sum()),
        "positive": int((target == 1).sum()),
        "restored": int(((event == 0) & (delta >= 12) & (delta < 48)).sum()),
    }
    return keep, stats


def build(split):
    CACHE.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    db = duckdb.connect(config={"threads": 3, "memory_limit": "900MB"})
    db.execute(
        f"create view ops as select * from 'data/{split}_operational_readouts.parquet'"
    )
    specs = pd.read_csv(RAW / f"{split}_specifications.csv").set_index(ID)
    assert specs.index.is_unique
    specs = specs.apply(lambda c: pd.to_numeric(c.str[3:]))
    train = split == "train"
    if train:
        tte = pd.read_csv(RAW / "train_tte.csv").set_index(ID)
        assert tte.index.is_unique
    rng = np.random.default_rng(SEED)
    frames = []
    audits = []
    for i in range(0, int(specs.index.max()) + 1, 1500):
        raw = db.sql(
            f"select * from ops where vehicle_id between {i} and {i + 1499}"
        ).df()
        if raw.empty:
            continue
        x = engineer(raw, db)
        f = dynamics(x, list(raw.columns[2:]))
        if train:
            keep, stats = sample(x, tte, rng)
            audits.append(stats)
        else:
            keep = pd.DataFrame(index=x.groupby(ID).tail(1).index)
        idx = keep.index
        part = pd.concat([x.loc[idx], f.loc[idx], keep], axis=1).join(
            specs, on=ID, validate="m:1"
        )
        frames.append(
            part.astype(
                {c: "float32" for c in part.select_dtypes("float") if c != "time_step"}
            )
        )
    db.close()
    data = pd.concat(frames, ignore_index=True)
    if train:
        summary = pd.DataFrame(audits).sum().to_dict()
        pool = data[data.pool]
        np.testing.assert_allclose(pool.groupby(ID).sample_weight.sum(), 1, atol=1e-6)
        summary.update(
            vehicles=pool[ID].nunique(),
            sampled=len(pool),
            positive_vehicles=pool.loc[pool.target == 1, ID].nunique(),
        )
        assert len(data[data.endpoint]) == summary["vehicles"] and summary[
            "positive"
        ] == int(pool.target.sum())
        pd.DataFrame([summary]).to_csv(OUT / "sampling.csv", index=False)
        print(summary, flush=True)
    else:
        assert data[ID].is_unique and set(data[ID]) == set(specs.index)
    data.to_parquet(CACHE / f"{split}.parquet", index=False)
    print(split, data.shape, flush=True)
    return data


if __name__ == "__main__":
    build("train")
    build("validation")
