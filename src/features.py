"""Generate past-only features in bounded memory, by vehicle partitions."""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .policy import labels

RAW = Path("data/raw")
HISTORY = (Path(__file__).resolve().parents[1] / "sql/history.sql").read_text(encoding="utf8")
ID = "vehicle_id"


def engineer(raw, db):
    cols = list(raw.columns[2:])
    x = raw.copy().assign(missing=raw[cols].isna().mean(axis=1))
    db.register("input_rows", x)
    a = db.sql(HISTORY).df()
    db.unregister("input_rows")
    g = a.groupby(ID, sort=False)
    derived = {"avg_gap": a.span / (a.n_obs - 1).replace(0, np.nan)}
    resets = np.zeros(len(a), dtype=int)
    for key in sorted({c.split("_")[0] for c in cols}):
        group = [c for c in cols if c.startswith(key + "_")]
        if len(group) > 1:
            total = a[group].sum(axis=1, min_count=len(group))
            for c in group:
                derived["share_" + c] = a[c] / total.replace(0, np.nan)
            derived["sum_" + key] = total
        else:
            c = group[0]
            diff = g[c].diff()
            resets += (diff < 0).astype(int).to_numpy()
            rate = diff.where(diff >= 0) / a.gap.replace(0, np.nan)
            dt = a.time_step - g.time_step.shift(5)
            long = a[c] - g[c].shift(5)
            derived["rate_" + c] = rate
            derived["trend_" + c] = rate - long.where(long >= 0) / dt.replace(0, np.nan)
            derived["mean_" + c] = g[c].expanding().mean().to_numpy()
            derived["std_" + c] = g[c].expanding().std().to_numpy()
    derived["resets"] = resets
    return pd.concat([a, pd.DataFrame(derived)], axis=1)


def prepare(split):
    db = duckdb.connect(config={"threads": 3, "memory_limit": "1100MB"})
    stem = split + "_operational_readouts"
    path = Path("data", stem + ".parquet")
    if not path.exists():
        db.execute(f"""COPY (SELECT * FROM read_csv('data/raw/{stem}.csv',header=true,
            types={{'vehicle_id':'BIGINT','time_step':'DOUBLE'}},sample_size=100000))
            TO '{path}.tmp' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 16384)""")
        Path(str(path) + ".tmp").replace(path)
    db.execute(f"create view ops as select * from '{path}'")
    stats = (
        db.sql("""select count(*) as records,count(distinct vehicle_id) as vehicles,
        count(*)-count(distinct (vehicle_id,time_step)) as duplicates,
        count(*) filter(where vehicle_id is null or time_step is null) as bad_key,
        min(vehicle_id) as first_id,max(vehicle_id) as last_id from ops""")
        .df()
        .iloc[0]
        .to_dict()
    )
    assert not stats["bad_key"] and not stats["duplicates"], stats
    specs = pd.read_csv(RAW / (split + "_specifications.csv")).set_index(
        ID, verify_integrity=True
    )
    specs = specs.apply(
        lambda col: pd.to_numeric(
            col.str.replace("Cat", "", regex=False), errors="raise"
        )
    )
    assert (
        len(specs)
        == stats["vehicles"]
        == {"train": 23550, "validation": 5046, "test": 5045}[split]
    )
    train = split == "train"
    if train:
        tte = pd.read_csv(RAW / "train_tte.csv").set_index(ID, verify_integrity=True)
        assert (
            len(tte) == 23550
            and tte.in_study_repair.sum() == 2272
            and stats["records"] == 1122452
        )
    rows = []
    missing = np.zeros(105, dtype=np.int64)
    gaps = []
    rng = np.random.default_rng(42)
    for start in range(int(stats["first_id"]), int(stats["last_id"]) + 1, 1800):
        raw = db.sql(
            f"select * from ops where vehicle_id >= {start} and vehicle_id < {start + 1800}"
        ).df()
        if raw.empty:
            continue
        assert raw.vehicle_id.isin(specs.index).all()
        missing += raw.iloc[:, 2:].isna().sum().to_numpy()
        a = engineer(raw, db)
        gaps.append(a.gap.dropna().to_numpy())
        stats["reset_rows"] = stats.get("reset_rows", 0) + int((a.resets > 0).sum())
        if train:
            event = tte.loc[a.vehicle_id]
            delta = np.round(
                event.length_of_study_time_step.to_numpy() - a.time_step.to_numpy(), 6
            )
            flag = event.in_study_repair.to_numpy()
            a["label"] = labels(delta, flag)
            for key, mask in [
                ("excluded", a.label < 0),
                ("boundary", (flag == 1) & np.isin(delta, [6, 12, 24, 48])),
            ]:
                stats[key] = stats.get(key, 0) + int(mask.sum())
            # Uniform random historical cuts within each eligible vehicle.
            a = a.loc[a.label >= 0].copy()
            a = a.iloc[rng.permutation(len(a))].groupby(ID).head(6)
        else:
            a = a.groupby(ID).tail(1)
        rows.append(
            a.astype(
                {
                    c: "float32"
                    for c in a.select_dtypes("float").columns
                    if c != "time_step"
                }
            )
        )
    df = pd.concat(rows, ignore_index=True).join(specs, on=ID, validate="m:1")
    stats.update(
        eligible_vehicles=df.vehicle_id.nunique(),
        cuts=len(df),
        overall_missing=missing.sum() / (105 * stats["records"]),
    )
    stats.update(
        dict(
            zip(
                ["gap_p10", "gap_p50", "gap_p90"],
                np.quantile(np.concatenate(gaps), [0.1, 0.5, 0.9]),
            )
        )
    )
    pd.Series(missing, index=raw.columns[2:], name="missing_rows").to_csv(
        f"results/{split}_missing.csv"
    )
    pd.DataFrame([stats]).to_csv(f"results/{split}_audit.csv", index=False)
    df.to_parquet(f"data/{split}_features.parquet", index=False)
    print(split, stats, flush=True)
    db.close()
    return df

