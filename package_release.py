"""Build only allowlisted public files. Never capture the virtual environment, SQLite or incoming data."""

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
FOLDER = "fleet-maintenance-analytics"
ARCHIVE = "FleetCare-v4.0.0.zip"


def package():
    names = (ROOT / "release-files.txt").read_text(encoding="utf8").splitlines()
    if len(names) != len(set(names)):
        raise ValueError("Duplicate release entries")
    dest = ROOT / ARCHIVE
    with ZipFile(dest, "w") as z:
        for name in names:
            f = ROOT / name
            if (
                not f.is_file()
                or f.is_symlink()
                or f.resolve().relative_to(ROOT).as_posix() != name
            ):
                raise ValueError(f"Missing or invalid release member: {name}")
            if name.startswith(
                ("runtime/", "output/", ".git/", "data/raw/")
            ) or name.endswith((".db", ".log", ".joblib", ".sqlite3", ".env")):
                raise ValueError(f"Private path: {name}")
            entry = ZipInfo(f"{FOLDER}/{name}", date_time=(2026, 1, 1, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, f.read_bytes())
    with ZipFile(dest) as z:
        assert z.testzip() is None and len(z.namelist()) == len(names)
        assert all(
            z.read(n) == (ROOT / name).read_bytes()
            for n, name in zip(z.namelist(), names)
        )
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    (ROOT / (ARCHIVE + ".sha256")).write_text(
        f"{digest}  {ARCHIVE}\n", encoding="ascii"
    )
    print(f"Verified {len(names)} files in {dest.name}  SHA256 {digest}")


if __name__ == "__main__":
    package()
