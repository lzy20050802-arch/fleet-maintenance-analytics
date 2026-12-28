"""Portable capacity explorer from locked replay scores."""

import json
from pathlib import Path

import pandas as pd

from .v2 import ID, OUT, rank_top


def render():
    series = {}
    for split in ("test", "validation"):
        d = pd.read_csv(OUT / f"{split}_scores.csv")
        top = [rank_top(d, m, 200) for m in ("v1", "v2")]
        series[split] = {
            "n": len(d),
            "urgent": int((d.label >= 3).sum()),
            "lines": [[0] + (a.label >= 3).cumsum().tolist() for a in top],
            "overlap": [
                len(set(top[0][ID].head(k)) & set(top[1][ID].head(k)))
                for k in range(201)
            ],
        }
    template = Path("docs/compare.template.html").read_text(encoding="utf8")
    Path("reports/第二阶段对比.html").write_text(
        template.replace("__VALUES__", json.dumps(series)), encoding="utf8"
    )


if __name__ == "__main__":
    render()
