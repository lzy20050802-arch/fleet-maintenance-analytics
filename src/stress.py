"""Paired operational sensitivity under repeated, synthetic job assignments."""

import pandas as pd

from .dispatch import OUT, ROOT, evaluate, plan_batch
from .workshop import P, scenarios


def stress(split, repeats=30):
    cfgs = [c for c in scenarios() if c["id"] in ("base", "parts_a")]
    path = ROOT / "results" / (split + ".csv")
    pred = pd.read_csv(path, usecols=["vehicle_id", *P])
    rows = []
    # Use a new job allocation for each seed, identical across the compared policies.
    for i in range(1, repeats + 1):
        seed = cfgs[0]["seed"] + i
        frozen = plan_batch(pred, [dict(c, seed=seed) for c in cfgs])
        truth = (
            pd.read_csv(path, usecols=["vehicle_id", "label"])
            .set_index("vehicle_id")
            .label
        )
        t, _ = evaluate(frozen, truth)
        rows.append(t.assign(seed=seed))
    runs = pd.concat(rows, ignore_index=True)
    runs.to_csv(OUT / split / "stress.csv", index=False)
    pairs = runs.set_index(["scenario", "method", "seed"]).sort_index()
    base = pairs.loc[("base", "milp")]
    records = []
    for a, b, name in [
        (base, pairs.loc[("base", "greedy")], "milp_vs_greedy"),
        (base, pairs.loc[("base", "density")], "milp_vs_density"),
        (pairs.loc[("parts_a", "milp")], base, "extra_a_vs_base"),
    ]:
        for metric in ["objective", "realized", "hits", "scheduled", "spend"]:
            d = a[metric] - b[metric]
            records.append(
                {
                    "comparison": name,
                    "metric": metric,
                    "seeds": len(d),
                    "mean": d.mean(),
                    "median": d.median(),
                    "p10": d.quantile(0.1),
                    "p90": d.quantile(0.9),
                    "wins": (d > 1e-5).sum(),
                    "ties": (d.abs() <= 1e-5).sum(),
                    "losses": (d < -1e-5).sum(),
                }
            )
    pd.DataFrame(records).to_csv(OUT / split / "sensitivity.csv", index=False)


if __name__ == "__main__":
    for s in ("test", "validation"):
        stress(s)
