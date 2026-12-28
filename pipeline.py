"""Run a frozen release verification or reproduce everything from nine raw CSVs."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=("check", "replay", "full"), nargs="?", default="check"
    )
    mode = parser.parse_args().mode
    steps = []
    if mode == "full":
        if list((ROOT / "data").glob("*.parquet")):
            parser.error(
                "For full reproduction use a fresh source extraction with data/raw only. See README."
            )
        steps.extend([["download.py"], ["run.py"], ["export_model.py"], ["run_v2.py"]])
    if mode != "check":
        steps.extend([["run_v3.py"], ["-m", "src.monitor"]])
    steps.extend(
        [
            ["-m", "pip", "check"],
            ["-m", "pytest", "-q", "--tb=short"],
            ["verify_services.py"],
        ]
    )
    log = ROOT / "runtime" / "pipeline.jsonl"
    log.parent.mkdir(exist_ok=True, parents=True)
    for args in steps:
        print("Running", " ".join(args), flush=True)
        start = time.monotonic()
        run = subprocess.run(
            [sys.executable, "-u", *args],
            cwd=ROOT,
            check=False,
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        with log.open("a", encoding="utf8") as f:
            f.write(
                json.dumps(
                    {
                        "mode": mode,
                        "step": args,
                        "exit_code": run.returncode,
                        "seconds": round(time.monotonic() - start, 2),
                        "ended_at": time.time(),
                    }
                )
                + "\n"
            )
        if run.returncode:
            raise SystemExit(run.returncode)


if __name__ == "__main__":
    main()
