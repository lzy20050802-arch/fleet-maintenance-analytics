"""Retrospective evaluation. Relative costs are not monetary savings."""

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix

from .policy import COST, GAIN, P, select

METHODS = [
    "time_step",
    "interval",
    "logistic",
    "forest",
    "ablation",
    "binary",
    "risk",
    "cost",
]


def score(d, split):
    y = d.label.to_numpy(dtype=int)
    urgent = y >= 3
    d["risk"] = d.p3 + d.p4
    d["cost"] = d[P] @ GAIN
    d.to_csv(f"results/{split}.csv", index=False)
    base = COST[y, 0].sum()
    rows = []
    for method in METHODS + ["random"]:
        random = method == "random"
        if not random:
            order = select(d, method, len(d))
            if method in ("risk", "cost"):
                order.head(50).to_csv(f"results/{split}_{method}50.csv", index=False)
        ap = average_precision_score(urgent, d[method]) if not random else urgent.mean()
        brier = (
            brier_score_loss(urgent, d[method])
            if method not in ["time_step", "cost", "random"]
            else np.nan
        )
        prev = 0
        for k in range(0, 201, 10):
            t = y if random else order.label.to_numpy(dtype=int)[:k]
            scale = k / len(y) if random else 1
            hits = (t >= 3).sum() * scale
            n = len(t) * scale
            rows.append(
                {
                    "method": method,
                    "k": k,
                    "selected": n,
                    "hits": hits,
                    "increment": hits - prev,
                    "false_alerts": n - hits,
                    "missed": urgent.sum() - hits,
                    "missed4": (y == 4).sum() - (t == 4).sum() * scale,
                    "precision": hits / n if n else 0,
                    "recall": hits / urgent.sum(),
                    "cost": base - GAIN[t].sum() * scale,
                    "AP": ap,
                    "brier": brier,
                }
            )
            prev = hits
    table = pd.DataFrame(rows)
    table.to_csv(f"results/{split}_capacity.csv", index=False)
    pred = (d[P].to_numpy() @ COST).argmin(1)
    cm = confusion_matrix(y, pred, labels=range(5))
    pd.DataFrame(cm).to_csv(f"results/{split}_confusion.csv")
    pd.DataFrame(cm * COST).to_csv(f"results/{split}_errors.csv")
    d[(d.n_obs < 3) | (d.missing > 0.3)].to_csv(
        f"results/{split}_review.csv", index=False
    )
    grouped = []
    temp = d.assign(
        age=pd.cut(d.time_step, [-np.inf, 100, 250, 400, np.inf]),
        density=pd.cut(d.n_obs, [0, 5, 20, 60, np.inf]),
        urgent=urgent,
    )
    for keys in [["Spec_0"], ["density"], ["age"], ["age", "Spec_0"]]:
        for name, g in temp.groupby(keys, observed=True):
            n = len(g)
            h = int(g.urgent.sum())
            lo, hi = binomtest(h, n).proportion_ci(method="wilson")
            grouped.append(
                {
                    "group": "+".join(keys),
                    "value": str(name),
                    "vehicles": n,
                    "hits": h,
                    "rate": h / n,
                    "low": lo,
                    "high": hi,
                }
            )
    pd.DataFrame(grouped).to_csv(f"results/{split}_groups.csv", index=False)
    print(split, table[table.k == 50].round(4).to_string(index=False), flush=True)
    return table


def bootstrap(d, method, k=50):
    """Each sampled vehicle copy is a separate simulated fleet member."""
    rng = np.random.default_rng(42)
    ids = d.vehicle_id.to_numpy()
    y = d.label.to_numpy(dtype=int)
    scores = [d[m].to_numpy() for m in (method, "time_step")]
    diffs = []
    for _ in range(1000):
        s = rng.integers(len(d), size=len(d))
        a, b = [y[s[np.lexsort((ids[s], -v[s]))[:k]]] for v in scores]
        diffs.append([(a >= 3).sum() - (b >= 3).sum(), GAIN[a].sum() - GAIN[b].sum()])
    return np.quantile(diffs, [0.025, 0.975], axis=0).T


def sensitivity(d):
    rows = []
    for c in [0, 5, 10, 20, 50, 100, 200, 500, 1000]:
        gain = GAIN.copy()
        gain[0] = -c
        a = d.assign(delta=d[P] @ gain)
        chosen = select(a[a.delta > 0], "delta", 50)
        rows.append(
            {
                "false_cost": c,
                "selected": len(chosen),
                "hits": (chosen.label >= 3).sum(),
                "realized_gain": gain[chosen.label.to_numpy(dtype=int)].sum(),
            }
        )
    pd.DataFrame(rows).to_csv("results/sensitivity.csv", index=False)
