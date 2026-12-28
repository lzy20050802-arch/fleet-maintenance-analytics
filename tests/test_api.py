import json
from contextlib import asynccontextmanager
from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest
from httpx import ASGITransport, AsyncClient

from api import create_app

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@asynccontextmanager
async def api_client(app):
    async with (
        app.router.lifespan_context(app),
        AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost"
        ) as client,
    ):
        yield client


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def payload():
    return {
        "orders": pd.read_csv(EXAMPLES / "work_orders.csv").to_dict("records"),
        "config": json.loads((EXAMPLES / "workshop.json").read_text(encoding="utf8")),
    }


async def test_schedule_and_persistent_runs(tmp_path, payload):
    db = tmp_path / "test.db"
    async with api_client(create_app(db)) as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        response = await client.post("/v1/schedule", json=payload)
        assert response.status_code == 200, response.text
        data = response.json()
        run_id = data["run_id"]
        assert data["summary"]["scheduled"] == 15
        assert len(data["work_orders"]) == 15
        assert len(data["unassigned"]) == len(payload["orders"]) - 15

        invalid = deepcopy(payload)
        invalid["orders"][0]["label"] = 4
        assert (await client.post("/v1/schedule", json=invalid)).status_code == 422
        items = (await client.get("/v1/runs")).json()["items"]
        assert len(items) == 1
        assert items[0]["run_id"] == run_id

    async with api_client(create_app(db)) as client:
        items = (await client.get("/v1/runs")).json()["items"]
        assert len(items) == 1 and items[0]["run_id"] == run_id
        detail = await client.get(f"/v1/runs/{run_id}")
        assert detail.status_code == 200
        assert detail.json()["run_id"] == run_id
        assert (await client.get("/v1/runs/unknown-run")).status_code == 404


@pytest.mark.parametrize(
    "change", ["probability", "duplicate", "label", "extra", "config"]
)
async def test_invalid_schedule_not_saved(tmp_path, payload, change):
    if change == "probability":
        payload["orders"][0]["p0"] = 0.9
    elif change == "duplicate":
        payload["orders"][1]["vehicle_id"] = payload["orders"][0]["vehicle_id"]
    elif change == "label":
        payload["orders"][0]["label"] = 4
    elif change == "extra":
        payload["orders"][0]["unexpected"] = True
    else:
        payload["config"]["days"] = 0
    async with api_client(create_app(tmp_path / "test.db")) as client:
        assert (await client.post("/v1/schedule", json=payload)).status_code == 422
        assert (await client.get("/v1/runs")).json()["items"] == []


async def test_predict(tmp_path):
    body = json.loads((EXAMPLES / "predict.json").read_text(encoding="utf8"))
    async with api_client(create_app(tmp_path / "test.db")) as client:
        response = await client.post("/v1/predict", json=body)
        assert response.status_code == 200, response.text
        predictions = response.json()["predictions"]
        assert predictions
        for prediction in predictions:
            assert {
                "vehicle_id",
                "p0",
                "p1",
                "p2",
                "p3",
                "p4",
                "risk",
            } <= prediction.keys()
        assert (await client.post("/v1/predict", json=[])).status_code == 422


async def test_monitor_http(tmp_path):
    async with api_client(create_app(tmp_path / "monitor.db")) as client:
        batch = {
            "observations": [
                {
                    "vehicle_id": i + 1,
                    "n_obs": 2,
                    "time_step": 41.0,
                    "missing": 0.0,
                    "risk": r,
                    "label": y,
                }
                for i, (r, y) in enumerate([(0.1, 0), (0.9, 4)])
            ]
        }
        result = await client.post("/v1/monitor", json=batch)
        assert result.json()["performance"]["ap"] == 1
        detail = (await client.get("/v1/runs")).json()["items"][0]
        assert "vehicle_id" not in json.dumps(detail)
        assert (
            await client.post("/v1/predict", content=b"x" * (12 * 1024 * 1024 + 1))
        ).status_code == 413
