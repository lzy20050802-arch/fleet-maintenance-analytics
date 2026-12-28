"""Smoke-test actual loopback processes on temporary ports; stop only those we start."""

import json
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from api_demo import demo

ROOT = Path(__file__).resolve().parent


@contextmanager
def service(command, endpoint, db):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    process = subprocess.Popen(
        [sys.executable, "-m", *command, str(port)],
        cwd=ROOT,
        env={
            **os.environ,
            "FLEETCARE_DB": str(db),
            "PYTHONUTF8": "1",
            "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
        },
    )
    client = build_opener(ProxyHandler({}))
    try:
        for _ in range(180):
            if process.poll() is not None:
                raise RuntimeError("Service terminated early")
            try:
                with client.open(f"http://127.0.0.1:{port}" + endpoint, timeout=2) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError(f"Timeout waiting for {endpoint}")
        yield port
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main():
    with tempfile.TemporaryDirectory() as folder:
        db = Path(folder) / "runs.db"
        with service(
            ["uvicorn", "api:app", "--host", "127.0.0.1", "--no-access-log", "--port"],
            "/health",
            db,
        ) as port:
            demo(port)
            with build_opener(ProxyHandler({})).open(
                f"http://127.0.0.1:{port}/openapi.json", timeout=10
            ) as response:
                assert "/v1/predict" in json.load(response)["paths"]
        conn = sqlite3.connect(db)
        try:
            assert conn.execute("select count(*) from runs").fetchone()[0] == 3
        finally:
            conn.close()
        with service(
            [
                "streamlit",
                "run",
                "dashboard/app.py",
                "--server.headless",
                "true",
                "--server.address",
                "127.0.0.1",
                "--server.port",
            ],
            "/_stcore/health",
            db,
        ):
            print("Dashboard health OK")


if __name__ == "__main__":
    main()
