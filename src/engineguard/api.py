"""The serving API.

    uvicorn engineguard.api:app --port 8000

The model is read once at start-up, from the first of:

- ``ENGINEGUARD_BUNDLE``: path to a bundle file (``python -m engineguard.registry`` writes one)
- ``ENGINEGUARD_MODEL_URI``: an MLflow model URI, default ``models:/engineguard-rul@champion``

Endpoints: ``POST /predict`` (one flight in, RUL and a 90% band out), ``GET /health``,
``GET /model`` (what the champion scored when it was built), ``GET /metrics`` (Prometheus
text format).
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field

from engineguard.drift import PSI_THRESHOLD, DriftMonitor
from engineguard.serving import InputError, Predictor

DEFAULT_URI = "models:/engineguard-rul@champion"


class PredictRequest(BaseModel):
    engine_id: int = Field(gt=0, description="which engine this flight belongs to")
    cycle: int = Field(gt=0, description="the flight number of this engine")
    readings: list[list[float]] = Field(
        description="one flight, in time order: one row per reading, one value per channel, "
                    "in the order GET /model lists under `columns`")


class DriftInfo(BaseModel):
    flag: bool = Field(description="true when this engine's recent flights look unlike training")
    max_psi: float | None = Field(description="strongest PSI over the flight conditions; null "
                                              "until enough flights have been seen")
    flights_seen: int
    drifted: list[str] = Field(description="the flight conditions over the threshold")
    threshold: float


class PredictResponse(BaseModel):
    engine_id: int
    cycle: int
    rul: float
    lower: float
    upper: float
    confidence: float
    n_windows: int
    model_version: str
    drift: DriftInfo


class Metrics:
    """Counters for /metrics, kept in memory (one process)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.requests = 0
        self.rejected = 0
        self.drift_alerts = 0
        self.latency_sum = 0.0

    def render(self) -> str:
        with self.lock:
            return (
                "# TYPE engineguard_predict_requests_total counter\n"
                f"engineguard_predict_requests_total {self.requests}\n"
                "# TYPE engineguard_predict_rejected_total counter\n"
                f"engineguard_predict_rejected_total {self.rejected}\n"
                "# TYPE engineguard_drift_alerts_total counter\n"
                f"engineguard_drift_alerts_total {self.drift_alerts}\n"
                "# TYPE engineguard_predict_latency_seconds_sum counter\n"
                f"engineguard_predict_latency_seconds_sum {self.latency_sum:.6f}\n")


def load_predictor() -> tuple[Predictor, str]:
    """Load the model named by the environment. Returns (predictor, version label)."""
    bundle_path = os.environ.get("ENGINEGUARD_BUNDLE")
    if bundle_path:
        pred = Predictor.load(bundle_path)
        return pred, f"bundle:{str(pred.meta.get('git_commit', 'unknown'))[:8]}"
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    uri = os.environ.get("ENGINEGUARD_MODEL_URI", DEFAULT_URI)
    model = mlflow.pyfunc.load_model(uri)
    version = uri
    if uri.startswith("models:/") and "@" in uri:
        name, alias = uri[len("models:/"):].split("@")
        number = MlflowClient().get_model_version_by_alias(name, alias).version
        version = f"{name}@{alias} v{number}"
    return model.unwrap_python_model().predictor, version


def create_app(predictor: Predictor | None = None, version: str = "injected") -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor, app.state.version = (
            (predictor, version) if predictor is not None else load_predictor())
        b = app.state.predictor.bundle
        app.state.threshold = float(b.get("drift_threshold", PSI_THRESHOLD))
        app.state.drift = DriftMonitor(b["drift_reference"], threshold=app.state.threshold)
        app.state.seen = set()   # (engine, cycle) pairs already counted by the drift monitor
        yield

    app = FastAPI(title="EngineGuard", version="0.1.0", lifespan=lifespan)
    app.state.metrics = Metrics()

    @app.get("/health")
    def health(request: Request):
        return {"status": "ok", "model_version": request.app.state.version}

    @app.get("/model")
    def model_info(request: Request):
        p: Predictor = request.app.state.predictor
        return {"model_version": request.app.state.version, "columns": p.columns,
                "window_length": p.length, "confidence": p.confidence,
                "band_half_width": p.band, "training": p.meta}

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest, request: Request):
        m: Metrics = request.app.state.metrics
        p: Predictor = request.app.state.predictor
        t0 = time.perf_counter()
        try:
            out = p.predict(np.asarray(req.readings, dtype=float))
        except InputError as e:
            with m.lock:
                m.rejected += 1
            raise HTTPException(status_code=422, detail=str(e)) from None
        mon: DriftMonitor = request.app.state.drift
        key = (req.engine_id, req.cycle)
        with m.lock:
            if key in request.app.state.seen:   # a repeated flight must not count twice
                status = mon.status(req.engine_id)
            else:
                request.app.state.seen.add(key)
                readings = dict(zip(p.columns, np.asarray(req.readings).mean(axis=0),
                                    strict=True))
                status = mon.update(req.engine_id, {c: readings[c] for c in mon.columns})
                m.drift_alerts += int(status["flag"])
            m.requests += 1
            m.latency_sum += time.perf_counter() - t0
        drift = DriftInfo(threshold=request.app.state.threshold,
                          **{k: status[k] for k in ("flag", "max_psi", "flights_seen",
                                                    "drifted")})
        return PredictResponse(engine_id=req.engine_id, cycle=req.cycle,
                               confidence=p.confidence,
                               model_version=request.app.state.version, drift=drift, **out)

    @app.get("/metrics")
    def metrics(request: Request):
        return Response(request.app.state.metrics.render(), media_type="text/plain")

    return app


app = create_app()
