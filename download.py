"""Download the nine CSV files from the versioned Scania archive with resume."""

import hashlib
import subprocess
from pathlib import Path

ROOT = Path("data/raw")
BASE = "https://scania.open.care.snd.se/downloads/public/2024-34/2/data/"


def download(name, digest):
    target = ROOT / name
    if not target.exists():
        partial = target.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "-fSL",
                "--retry",
                "8",
                "--connect-timeout",
                "30",
                "--speed-limit",
                "500",
                "--speed-time",
                "90",
                "-C",
                "-",
                "-o",
                str(partial),
                BASE + name,
            ],
            check=True,
        )
        check(partial, digest)
        partial.replace(target)
    else:
        check(target, digest)
    print("Verified", name, flush=True)


def check(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"File differs from project manifest: {path}")


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    for line in Path("docs/data.sha256").read_text().splitlines():
        digest, name = line.split()
        download(name, digest)
