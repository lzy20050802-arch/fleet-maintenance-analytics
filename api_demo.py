"""Run an outcome-free example against the local HTTP service."""

import argparse
import json
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent


def demo(port=8000):
    client = build_opener(ProxyHandler({}))

    def request(path, body=None):
        payload = (
            None if body is None else json.dumps(body, allow_nan=False).encode("utf8")
        )
        req = Request(
            f"http://127.0.0.1:{port}" + path,
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with client.open(req, timeout=90) as response:
            return json.load(response)

    def example(name):
        return json.loads((ROOT / "examples" / name).read_text(encoding="utf8"))

    assert request("/health")["status"] == "ok"
    predictions = request("/v1/predict", example("predict.json"))["predictions"]
    orders = [
        dict(
            vehicle_id=row["vehicle_id"],
            job="ABC"[i % 3],
            **{f"p{j}": row[f"p{j}"] for j in range(5)},
        )
        for i, row in enumerate(predictions)
    ]
    result = request(
        "/v1/schedule", {"config": example("workshop.json"), "orders": orders}
    )
    stats = request(
        "/v1/monitor",
        {
            "observations": [
                {
                    k: r[k]
                    for k in ["vehicle_id", "risk", "n_obs", "time_step", "missing"]
                }
                for r in predictions
            ]
        },
    )
    run = request("/v1/runs/" + result["run_id"])
    assert run["summary"] == result["summary"] and stats["performance"] is None
    assert len(predictions) == len(result["work_orders"]) + len(result["unassigned"])
    print(
        json.dumps(
            {
                "predicted": len(predictions),
                "scheduled": run["summary"]["scheduled"],
                "monitor": stats["metrics"][0]["flag"],
                "run_id": run["run_id"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    demo(parser.parse_args().port)
