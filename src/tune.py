"""Prespecified screening on training vehicles. No test partition access."""

import hashlib
import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

from .v2 import CACHE, ID, META, OUT, SEED, rank_top, split_vehicles

# leaves, boosting rounds, minimum leaf size, positive multiplier, sampling design, dynamic inputs
CONFIGS = {
    "base12": (16, 95, 60, 1, "equal", False),
    "dynamic": (16, 95, 60, 1, "equal", True),
    "positive5": (16, 95, 60, 5, "equal", True),
    "shallow": (7, 150, 110, 3, "equal", True),
    "recent": (12, 115, 70, 2, "late", True),
    "balanced": (10, 125, 80, 2, "sample", True),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def columns(df, cfg):
    features = [c for c in df if c not in META]
    if not cfg[-1]:
        features = [
            c for c in features if not c.startswith(("recent", "ratio_", "usage_"))
        ]
    assert not set(features) & {
        "target",
        "label",
        "in_study_repair",
        "length_of_study_time_step",
        ID,
    }
    return features


def train(df, name):
    cfg = CONFIGS[name]
    leaves, steps, size, boost, scheme, _ = cfg
    cols = columns(df, cfg)
    assert df.pool.all()
    w = df.sample_weight.to_numpy(dtype=float, copy=True)
    if scheme == "late":
        w *= np.where(df.last_window, 4.0, 1.0)
    if scheme == "sample":
        w[:] = 1.0
    w *= np.where(df.target == 1, boost, 1)
    model = lgb.LGBMClassifier(
        n_estimators=steps,
        num_leaves=leaves,
        min_child_samples=size,
        learning_rate=0.05,
        reg_lambda=3,
        colsample_bytree=0.7,
        max_bin=127,
        n_jobs=4,
        random_state=SEED,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )
    model.fit(
        df[cols],
        df.target,
        sample_weight=w / w.mean(),
        categorical_feature=[c for c in cols if c.startswith("Spec_")],
    )
    return model


def margin(model, df):
    return model.predict(df[model.feature_name_], raw_score=True)


def calibrate(z, y):
    lr = LogisticRegression(max_iter=500).fit(np.asarray(z).reshape(-1, 1), y)
    if lr.coef_[0, 0] <= 0:
        raise ValueError("Reversed ranking")
    return lr


def proba(lr, z):
    return lr.predict_proba(np.asarray(z).reshape(-1, 1))[:, 1]


def metrics(df, z, k):
    rank = rank_top(df[[ID, "target"]].assign(risk=z), "risk", len(df))
    ap = average_precision_score(df.target, z)
    h = int(rank.target.head(k).sum())
    h2 = int(rank.target.head(2 * k).sum())
    return {
        "vehicles": len(df),
        "urgent": int(df.target.sum()),
        "AP": ap,
        "brier": brier_score_loss(df.target, z),
        "k": k,
        "hits": h,
        "hits_2k": h2,
        "utility": 0.50 * ap + 0.30 * h / k + 0.20 * h2 / (2 * k),
    }


def screen():
    data = pd.read_parquet(CACHE / "train.parquet")
    groups = split_vehicles(data[ID].unique())
    pd.concat(
        [pd.DataFrame({ID: ids, "group": key}) for key, ids in groups.items()]
    ).to_csv(OUT / "groups.csv", index=False)
    fit = data.loc[data[ID].isin(groups["fit"]) & data.pool]
    cal = data.loc[data[ID].isin(groups["cal"]) & data.endpoint]
    hold = data.loc[data[ID].isin(groups["select"]) & data.endpoint]
    assert len(cal) == len(groups["cal"]) and len(hold) == len(groups["select"])
    trials = []
    for name, cfg in CONFIGS.items():
        model = train(fit, name)
        lr = calibrate(margin(model, cal), cal.target)
        z = proba(lr, margin(model, hold))
        row = dict(
            model=name,
            features=model.n_features_in_,
            leaves=cfg[0],
            rounds=cfg[1],
            min_leaf=cfg[2],
            boost=cfg[3],
            weights=cfg[4],
            **metrics(hold, z, 35),
        )
        trials.append(row)
        print(row, flush=True)
    result = pd.DataFrame(trials).sort_values(
        ["utility", "model"], ascending=[False, True]
    )
    result.to_csv(OUT / "screen.csv", index=False)
    return result.model.head(2).tolist()


def finalize(names):
    data = pd.read_parquet(CACHE / "train.parquet")
    fit = data[data.pool]
    valid = pd.read_parquet(CACHE / "validation.parquet")
    truth = pd.read_csv("data/raw/validation_labels.csv")
    valid = valid.merge(truth, on=ID, validate="1:1")
    assert len(valid) == len(truth) == 5046 and set(valid[ID]).isdisjoint(data[ID])
    valid["target"] = (valid.class_label >= 3).astype(int)
    models = [train(fit, name) for name in names]
    scores = {name: margin(model, valid) for name, model in zip(names, models)}
    scores["ensemble"] = np.mean(list(scores.values()), axis=0)
    valid_stats = []
    for key, z in scores.items():
        # Only rank metrics affect choice. Brier on validation after recalibration is in-sample.
        lr = calibrate(z, valid.target)
        valid_stats.append({"model": key, **metrics(valid, proba(lr, z), 50)})
    selection = pd.DataFrame(valid_stats).sort_values(
        ["utility", "model"], ascending=[False, True]
    )
    selection.rename(columns={"brier": "brier_calibration_fit"}).to_csv(
        OUT / "validation_search.csv", index=False
    )
    key = selection.iloc[0].model
    selected = names if key == "ensemble" else [key]
    lr = calibrate(scores[key], valid.target)
    bundle = {
        "models": [models[names.index(n)] for n in selected],
        "names": selected,
        "cal": lr,
    }
    path = CACHE / "locked.joblib"
    joblib.dump(bundle, path)
    lock = {
        "primary": "binary_12_units",
        "selected": selected,
        "model_sha256": digest(path),
        "validation_vehicles": 5046,
        "calibration": "Platt on validation margins",
        "capacity": 50,
        "utility": "0.50 AP + 0.30 precision@k + 0.20 precision@2k",
        "seed": SEED,
        "acceptance": "paired bootstrap lower bound of hits@50 gain > 0 and AP >= v1",
        "configuration": {n: CONFIGS[n] for n in selected},
    }
    (OUT / "lock.json").write_text(json.dumps(lock, indent=2), encoding="utf8")
    print(selection.to_string(index=False), flush=True)
    print(lock, flush=True)


if __name__ == "__main__":
    finalize(screen())
