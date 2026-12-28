"""Additional uncertainty diagnostics. The model and selection rule do not change."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .policy import GAIN
from .v2 import ID, OUT, SEED, rank_top


def intervals(df, draws=2000):
    rng = np.random.default_rng(SEED)
    y = df.label.to_numpy(dtype=int)
    ids = df[ID].to_numpy()
    s = df[["v1", "v2"]].to_numpy().T
    samples = []
    for _ in range(draws):
        pick = rng.integers(0, len(y), len(y))
        cls = y[pick]
        urgent = cls >= 3
        a, b = [cls[np.lexsort((ids[pick], -v[pick]))[:200]] for v in s]
        ap1, ap2 = [average_precision_score(urgent, v[pick]) for v in s]
        samples.append(
            [
                ap2 - ap1,
                *[
                    (b[:k] >= 3).sum() - (a[:k] >= 3).sum()
                    for k in (20, 50, 70, 100, 200)
                ],
                GAIN[b[:50]].sum() - GAIN[a[:50]].sum(),
            ]
        )
    ci = np.quantile(samples, [0.025, 0.975], axis=0).T
    return pd.DataFrame(
        ci,
        index=[
            "AP",
            "hits20",
            "hits50",
            "hits70",
            "hits100",
            "hits200",
            "cost_reduction50",
        ],
        columns=["low", "high"],
    )


def diagnostics():
    df = pd.read_csv(OUT / "test_scores.csv")
    ci = intervals(df)
    ci.to_csv(OUT / "intervals.csv", index_label="metric")
    print(ci)
    rows = []
    for split in ["validation", "test"]:
        data = pd.read_csv(OUT / f"{split}_scores.csv")
        for m in ["v1", "v2"]:
            for bin_, part in data.groupby(
                pd.cut(
                    data[m], [0, 0.01, 0.02, 0.05, 0.10, 0.2, 1], include_lowest=True
                ),
                observed=True,
            ):
                rows.append(
                    {
                        "split": split,
                        "model": m,
                        "band": str(bin_),
                        "vehicles": len(part),
                        "predicted": part[m].mean(),
                        "observed": (part.label >= 3).mean(),
                        "hits": int((part.label >= 3).sum()),
                    }
                )
    pd.DataFrame(rows).to_csv(OUT / "calibration.csv", index=False)
    a, b = [set(rank_top(df, m, 50)[ID]) for m in ("v1", "v2")]
    counts = []
    for name, subset in [("both", a & b), ("only_v1", a - b), ("only_v2", b - a)]:
        group = df[df[ID].isin(subset)]
        counts.append(
            dict(
                group=name,
                n=len(group),
                hits=(group.label >= 3).sum(),
                **{f"class_{i}": (group.label == i).sum() for i in range(5)},
            )
        )
    pd.DataFrame(counts).to_csv(OUT / "overlap.csv", index=False)


if __name__ == "__main__":
    diagnostics()
