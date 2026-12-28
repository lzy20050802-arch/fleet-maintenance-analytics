"""Fit with grouped folds. No validation or test labels are used here."""

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .policy import P

SAMPLING = ["n_obs", "gap", "avg_gap", "span", "missing", "history_missing"]


def tree(multi=False):
    return lgb.LGBMClassifier(
        n_estimators=110 if multi else 85,
        learning_rate=0.055,
        num_leaves=16,
        min_child_samples=55,
        reg_lambda=2,
        colsample_bytree=0.72,
        random_state=42,
        n_jobs=4,
        verbosity=-1,
        force_col_wise=True,
        objective="multiclass" if multi else "binary",
    )


def fit(train):
    x = train.drop(columns=["vehicle_id", "label"])
    y = train.label.to_numpy()
    group = train.vehicle_id
    w = 1 / group.groupby(group).transform("size").to_numpy()
    w = w / w.mean()
    cats = [c for c in x if c.startswith("Spec_")]
    oof = np.empty((len(x), 5))
    records = []
    for i, (a, b) in enumerate(
        StratifiedGroupKFold(3, shuffle=True, random_state=42).split(x, y, group)
    ):
        assert set(group.iloc[a]).isdisjoint(group.iloc[b])
        m = tree(True).fit(
            x.iloc[a], y[a], sample_weight=w[a], categorical_feature=cats
        )
        oof[b] = m.predict(x.iloc[b], raw_score=True)
        records.append(
            {
                "fold": i,
                "vehicles": group.iloc[b].nunique(),
                "urgent": int(sum(y[b] >= 3)),
                "AP": average_precision_score(
                    y[b] >= 3,
                    m.predict_proba(x.iloc[b])[:, 3:].sum(1),
                    sample_weight=w[b],
                ),
            }
        )
        print(records[-1], flush=True)
    pd.DataFrame(records).to_csv("results/group_cv.csv", index=False)
    cal = LogisticRegression(max_iter=500).fit(oof, y, sample_weight=w)
    models = {
        "cal": cal,
        "main": tree(True).fit(x, y, sample_weight=w, categorical_feature=cats),
    }
    binary = y >= 3
    lr = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(alpha=50, max_iter=500),
    )
    models["logistic"] = lr.fit(x, binary, logisticregression__sample_weight=w)
    models["interval"] = tree().fit(
        x[["n_obs", "gap", "avg_gap", "span"]], binary, sample_weight=w
    )
    models["ablation"] = tree().fit(
        x.drop(columns=SAMPLING), binary, sample_weight=w, categorical_feature=cats
    )
    models["binary"] = tree().fit(x, binary, sample_weight=w, categorical_feature=cats)
    models["forest"] = RandomForestClassifier(
        n_estimators=65,
        min_samples_leaf=12,
        max_depth=12,
        max_samples=0.55,
        n_jobs=4,
        random_state=42,
    ).fit(x, binary, sample_weight=w)
    joblib.dump(models, "data/models.joblib")
    return models


def predict(models, df):
    x = df.drop(columns="vehicle_id")
    m = models["main"]
    raw = m.predict(x, raw_score=True)
    out = df[
        ["vehicle_id", "time_step", "n_obs", "missing", "Spec_0", "avg_gap", "resets"]
    ].copy()
    out[P] = models["cal"].predict_proba(raw)
    for key in ["logistic", "interval", "ablation", "binary", "forest"]:
        inp = (
            x[["n_obs", "gap", "avg_gap", "span"]]
            if key == "interval"
            else x.drop(columns=SAMPLING)
            if key == "ablation"
            else x
        )
        out[key] = models[key].predict_proba(inp)[:, 1]
    # TreeSHAP contributions explain the raw class-4 margin, before calibration.
    shap = m.predict(x, pred_contrib=True).reshape(len(x), 5, -1)[:, 4, :]
    np.testing.assert_allclose(shap.sum(1), raw[:, 4], atol=1e-5)
    cols = np.asarray(x.columns)
    out["reason"] = [
        " / ".join(f"{cols[j]} {r[j]:+.2f}" for j in np.argsort(-np.abs(r))[:3])
        for r in shap[:, :-1]
    ]
    return out
