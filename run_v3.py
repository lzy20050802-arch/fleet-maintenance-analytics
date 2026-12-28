"""Regenerate the two workshop replays, operational sensitivity, and portable view."""

import json

import pandas as pd

from src.dispatch import OUT, ROOT, main
from src.stress import stress


def render():
    frames = {}
    for split in ("validation", "test"):

        def records(name, split=split):
            return json.loads(
                pd.read_csv(OUT / split / name).to_json(
                    orient="records", double_precision=15
                )
            )

        frames[split] = {
            "summary": records("summary.csv"),
            "jobs": records("schedules.csv"),
        }
    template = (ROOT / "docs/dispatch.template.html").read_text(encoding="utf8")
    page = template.replace(
        "__DISPATCH__", json.dumps(frames, ensure_ascii=False).replace("<", "\\u003c")
    )
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/五日检修排程.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    main()
    for split in ("test", "validation"):
        stress(split)
    render()
