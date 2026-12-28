"""Local FleetCare API. Only aggregate run summaries are persisted."""

import json
import logging
import os
import sqlite3
import time
from contextlib import asynccontextmanager, closing
from datetime import UTC, datetime
from pathlib import Path
from threading import BoundedSemaphore
from typing import Annotated, Literal
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from src.intake import schedule_bytes
from src.monitor import monitor
from src.serving import ROOT, Predictor

VERSION = "4.0.0"
log = logging.getLogger("uvicorn.error")
VehicleID = Annotated[int, Field(gt=0, lt=10**18)]
Probability = Annotated[FiniteFloat, Field(ge=0, le=1)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Vehicle(Strict):
    vehicle_id: VehicleID
    specs: dict[str, Annotated[int, Field(ge=0, le=100000)]]
    readings: list[dict[str, FiniteFloat | None]] = Field(min_length=1, max_length=5000)


class Batch(Strict):
    vehicles: list[Vehicle] = Field(min_length=1, max_length=500)


class Order(Strict):
    vehicle_id: VehicleID
    job: Literal["A", "B", "C"]
    p0: Probability
    p1: Probability
    p2: Probability
    p3: Probability
    p4: Probability


class Workshop(Strict):
    orders: list[Order] = Field(min_length=1, max_length=20000)
    config: dict


class Observation(Strict):
    vehicle_id: VehicleID
    n_obs: int = Field(gt=0)
    time_step: FiniteFloat = Field(ge=0)
    missing: Probability
    risk: Probability
    label: int | None = Field(None, ge=0, le=4)


class Monitoring(Strict):
    observations: list[Observation] = Field(min_length=1, max_length=20000)


def create_app(db_path=None):
    db = Path(
        db_path or os.getenv("FLEETCARE_DB", ROOT / "runtime" / "fleetcare.sqlite3")
    )
    gate = BoundedSemaphore(1)

    @asynccontextmanager
    async def lifespan(app):
        db.parent.mkdir(exist_ok=True, parents=True)
        with closing(sqlite3.connect(db)) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, created TEXT NOT NULL, kind TEXT NOT NULL, summary TEXT NOT NULL)"
            )
            conn.commit()
        app.state.predictor = Predictor()
        yield

    service = FastAPI(
        title="FleetCare",
        version=VERSION,
        lifespan=lifespan,
        description="Local decision support. Simulated work orders require human review.",
    )

    def save(kind, summary):
        rid = uuid4().hex
        with closing(sqlite3.connect(db, timeout=10)) as conn:
            conn.execute(
                "INSERT INTO runs VALUES (?,?,?,?)",
                (
                    rid,
                    datetime.now(UTC).isoformat(),
                    kind,
                    json.dumps(summary, allow_nan=False),
                ),
            )
            conn.commit()
        return rid

    @service.middleware("http")
    async def record(request: Request, call_next):
        start = time.monotonic()
        if request.method == "POST":
            limit = 12 * 1024 * 1024
            size = 0
            chunks = []
            async for chunk in request.stream():
                size += len(chunk)
                if size > limit:
                    return JSONResponse({"detail": "Request exceeds 12 MiB"}, 413)
                chunks.append(chunk)
            request._body = b"".join(chunks)
        response = await call_next(request)
        log.info(
            "FleetCare %s %s %d %.1fms",
            request.method,
            getattr(request.scope.get("route"), "path", "unknown"),
            response.status_code,
            (time.monotonic() - start) * 1000,
        )
        return response

    @service.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse(
            {
                "detail": [
                    {"field": e["loc"], "message": e["msg"]} for e in exc.errors()[:8]
                ]
            },
            422,
        )

    @service.exception_handler(ValueError)
    async def bad_data(request, exc):
        return JSONResponse({"detail": str(exc)}, 422)

    @service.exception_handler(sqlite3.Error)
    async def unavailable(request, exc):
        log.error("Run storage unavailable: %s", type(exc).__name__)
        return JSONResponse({"detail": "Run storage unavailable"}, 503)

    @service.get("/health")
    def health():
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("SELECT 1 FROM runs LIMIT 1")
        return {
            "status": "ok",
            "version": VERSION,
            "model": service.state.predictor.meta["model"],
        }

    @service.get("/v1/schema")
    def schema():
        meta = service.state.predictor.meta
        return {k: meta[k] for k in ("model", "sensors", "specs", "sha256")}

    @service.post("/v1/predict")
    def predict(batch: Batch):
        rows = service.state.predictor.predict(batch.model_dump()["vehicles"])
        summary = {
            "vehicles": len(rows),
            "mean_risk": sum(v["risk"] for v in rows) / len(rows),
            "review": sum(v["review"] for v in rows),
            "model": service.state.predictor.meta["sha256"],
        }
        return {"run_id": save("predict", summary), "predictions": rows}

    @service.post("/v1/schedule")
    def schedule(workshop: Workshop):
        if not gate.acquire(blocking=False):
            raise HTTPException(429, "Scheduler busy. Retry later.")
        try:
            data = workshop.model_dump()
            orders = pd.DataFrame(data["orders"]).to_csv(index=False).encode()
            summary, plan, left, daily, _ = schedule_bytes(
                orders, json.dumps(data["config"], allow_nan=False).encode()
            )
            return {
                "run_id": save("schedule", summary),
                "summary": summary,
                "work_orders": plan.to_dict("records"),
                "unassigned": left.to_dict("records"),
                "daily": daily.to_dict("records"),
            }
        except RuntimeError as exc:
            raise HTTPException(
                503, "No certified schedule within solver limits"
            ) from exc
        finally:
            gate.release()

    @service.post("/v1/monitor")
    def observe(batch: Monitoring):
        summary = monitor(pd.DataFrame(batch.model_dump()["observations"]))
        return dict(run_id=save("monitor", summary), **summary)

    def fetch(rid, limit):
        sql = "SELECT run_id,created,kind,summary FROM runs"
        args = [limit]
        if rid is not None:
            sql += " WHERE run_id=?"
            args.insert(0, rid)
        with closing(sqlite3.connect(db)) as conn:
            return [
                {"run_id": r, "created": t, "kind": k, "summary": json.loads(s)}
                for r, t, k, s in conn.execute(
                    sql + " ORDER BY rowid DESC LIMIT ?", args
                )
            ]

    @service.get("/v1/runs")
    def history(limit: int = Query(20, ge=1, le=100)):
        return {"items": fetch(None, limit)}

    @service.get("/v1/runs/{run_id}")
    def run(run_id: str):
        items = fetch(run_id, 1)
        if not items:
            raise HTTPException(404, "Unknown run")
        return items[0]

    return service


app = create_app()
