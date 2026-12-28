"""Compare a separately retrained project with this frozen research release."""

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def verify(candidate):
    if candidate.resolve() == ROOT:
        raise ValueError("Use a different directory for the reproduction run")
    paths = sorted(
        Path(line)
        for line in (ROOT / "release-files.txt").read_text(encoding="utf8").splitlines()
        if line.startswith("results/")
        and line.endswith(".csv")
        and not line.startswith("results/v3/example/")
    )
    if not paths:
        raise ValueError("No result files listed")
    for path in paths:
        expected, actual = [
            pd.read_csv(folder / path).drop(columns=["seconds"], errors="ignore")
            for folder in (ROOT, candidate)
        ]
        pd.testing.assert_frame_equal(
            expected, actual, obj=str(path), check_exact=False, rtol=1e-6, atol=1e-8
        )
    print(f"Matched {len(paths)} result tables excluding solver runtimes")
    for name in ("models/v1.txt", "models/v1.json", "results/monitor.json"):
        original, reproduced = ROOT / name, candidate / name
        # Git checkouts can change JSON line endings across Windows and Linux.
        if name.endswith(".json"):
            matches = original.read_text(encoding="utf8") == reproduced.read_text(
                encoding="utf8"
            )
        else:
            matches = original.read_bytes() == reproduced.read_bytes()
        if not matches:
            raise ValueError(f"{name} differs from the frozen reference")
        print(name, "identical")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "candidate", type=Path, help="Root of a separate full pipeline run"
    )
    verify(parser.parse_args().candidate)
