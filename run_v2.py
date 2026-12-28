"""Reproduce the second-stage experiment, preserving all v1 outputs."""

import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

from src.compare import replay
from src.tune import finalize, screen
from src.v2 import build
from src.v2_report import render
from src.v2_stats import diagnostics


def main():
    for split in ["train", "validation", "test"]:
        if not Path(f"data/{split}_operational_readouts.parquet").exists():
            raise FileNotFoundError("Run download.py and run.py first. See README.md.")
    build("train")
    build("validation")
    finalize(screen())
    replay()
    diagnostics()
    render()


if __name__ == "__main__":
    main()
