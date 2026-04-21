"""
FastAPI application for time series anomaly detection.

Endpoints
---------
POST /detect
    Accept a time series payload, run detection, return results + alerts.

GET /alerts
    List stored alerts with optional filtering.

GET /alerts/{alert_id}/acknowledge
    Acknowledge a specific alert.

GET /stream
    Server-Sent Events (SSE) stream of real-time anomaly detections.

GET /health
    Health check.

GET /metrics
    Summary statistics (alert counts, uptime, etc.).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import AsyncGenerator, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Path setup – allow running from project root
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import FeatureExtractor
from src.models.isolation_forest import IsolationForestDetector
from src.models.lstm_autoencoder import LSTMAutoencoderDetector
from src.models.ensemble import EnsembleDetector
from src.detector import SlidingWindowDetector, DetectionResult
from src.alerts import AlertManager, Severity
from src.generator import build_default_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application startup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Time Series Anomaly Detection API",
    description="Production anomaly detection with Isolation Forest + LSTM Autoencoder ensemble.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_START_TIME = time.time()

# ---------------------------------------------------------------------------
# Global state (lazy-initialised on first request)
# ---------------------------------------------------------------------------

WINDOW_SIZE = int(os.getenv("WINDOW_SIZE", "50"))
STEP = int(os.getenv("STEP", "5"))
COOLDOWN = float(os.getenv("COOLDOWN_SECONDS", "30"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "models"))

_alert_manager: Optional[AlertManager] = None
_detector: Optional[SlidingWindowDetector] = None
_sse_queue: asyncio.Queue = asyncio.Queue(maxsize=256)


def _build_detector() -> SlidingWindowDetector:
    """
    Load pre-trained models if available, otherwise train on synthetic data.
    """
    if_path = MODEL_DIR / "isolation_forest.pkl"
    lstm_path = MODEL_DIR / "lstm_autoencoder.pt"

    if if_path.exists() and lstm_path.exists():
        logger.info("Loading pre-trained models from %s", MODEL_DIR)
        if_det = IsolationForestDetector.load(if_path)
        lstm_det = LSTMAutoencoderDetector.load(lstm_path)
    else:
        logger.warning("Pre-trained models not found. Training on synthetic data …")
        df, _ = build_default_dataset(n_samples=2000)
        values = df["value"].to_numpy()
        extractor = FeatureExtractor(window_size=WINDOW_SIZE)
        feature_matrix = extractor.transform(values, step=STEP)
        n = len(values)
        windows = np.stack(
            [values[i : i + WINDOW_SIZE] for i in range(0, n - WINDOW_SIZE + 1, STEP)]
        )
        if_det = IsolationForestDetector(contamination=0.05)
        if_det.fit(feature_matrix)
        lstm_det = LSTMAutoencoderDetector(
            window_size=WINDOW_SIZE, epochs=20, batch_size=64
        )
        lstm_det.fit(windows)

    ens = EnsembleDetector(if_detector=if_det, lstm_detector=lstm_det, mode="hard")
    ens._is_fitted = True

    return SlidingWindowDetector(
        model=ens,
        window_size=WINDOW_SIZE,
        step=STEP,
        model_type="ensemble",
    )


def get_detector() -> SlidingWindowDetector:
    global _detector
    if _detector is None:
        _detector = _build_detector()
    return _detector


def get_alert_manager() -> AlertManager:
    global _alert_manager
    if _alert_manager is None:
        _alert_manager = AlertManager(cooldown_seconds=COOLDOWN)
        # Push new alerts to SSE queue
        _alert_manager.subscribe(_sse_push)
    return _alert_manager


def _sse_push(alert) -> None:
    """Non-blocking push to SSE queue."""
    try:
        _sse_queue.put_nowait(alert.to_dict())
    except asyncio.QueueFull:
        logger.warning("SSE queue full; dropping alert %d", alert.alert_id)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class TimeSeriesPayload(BaseModel):
    values: List[float] = Field(..., min_length=1, description="Raw time series values")
    timestamps: Optional[List[str]] = Field(
        None, description="ISO-8601 timestamps (optional)"
    )
    window_size: Optional[int] = Field(None, ge=10, le=1000)
    step: Optional[int] = Field(None, ge=1, le=500)


class DetectionResponse(BaseModel):
    n_windows: int
    n_anomalies: int
    anomaly_rate: float
    avg_latency_ms: float
    alerts_emitted: int
    detections: List[dict]


class AlertResponse(BaseModel):
    alerts: List[dict]
    summary: dict


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok", "uptime_seconds": round(time.time() - _START_TIME, 1)}


@app.get("/metrics")
def metrics():
    am = get_alert_manager()
    return {
        "uptime_seconds": round(time.time() - _START_TIME, 1),
        "alerts": am.summary(),
        "total_alerts_ever": am.total_alerts,
    }


@app.post("/detect", response_model=DetectionResponse)
def detect(payload: TimeSeriesPayload):
    """
    Run anomaly detection on the provided time series.

    The request body must include a `values` array.  Optionally supply
    `timestamps`, `window_size`, and `step` to override defaults.
    """
    values = np.array(payload.values, dtype=np.float64)

    if len(values) < 10:
        raise HTTPException(status_code=422, detail="At least 10 values required.")

    # Parse timestamps
    timestamps = None
    if payload.timestamps:
        try:
            timestamps = np.array(
                [pd.Timestamp(ts) for ts in payload.timestamps]
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid timestamp: {exc}")

    detector = get_detector()
    am = get_alert_manager()

    # Override window/step if provided
    if payload.window_size:
        detector.window_size = payload.window_size
        detector.feature_extractor.window_size = payload.window_size
    if payload.step:
        detector.step = payload.step

    results = detector.detect(values, timestamps=timestamps)
    alerts = am.process_batch(results)

    latencies = [r.latency_ms for r in results]
    avg_latency = float(np.mean(latencies)) if latencies else 0.0

    return DetectionResponse(
        n_windows=len(results),
        n_anomalies=sum(r.is_anomaly for r in results),
        anomaly_rate=round(sum(r.is_anomaly for r in results) / max(len(results), 1), 4),
        avg_latency_ms=round(avg_latency, 4),
        alerts_emitted=len(alerts),
        detections=[
            {
                "window_idx": r.window_idx,
                "sample_idx": r.sample_idx,
                "timestamp": r.timestamp.isoformat() if r.timestamp else None,
                "score": round(r.score, 6),
                "is_anomaly": r.is_anomaly,
                "latency_ms": round(r.latency_ms, 4),
            }
            for r in results
        ],
    )


@app.get("/alerts", response_model=AlertResponse)
def get_alerts(
    severity: Optional[str] = Query(None, description="Filter: low | medium | high"),
    limit: int = Query(50, ge=1, le=500),
    acknowledged: Optional[bool] = Query(None),
):
    """Retrieve stored alerts with optional filtering."""
    am = get_alert_manager()
    sev = Severity(severity) if severity else None
    alerts = am.get_alerts(severity=sev, limit=limit, acknowledged=acknowledged)
    return AlertResponse(
        alerts=[a.to_dict() for a in alerts],
        summary=am.summary(),
    )


@app.get("/alerts/{alert_id}/acknowledge")
def acknowledge_alert(alert_id: int):
    """Acknowledge a specific alert by ID."""
    am = get_alert_manager()
    found = am.acknowledge(alert_id)
    if not found:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found.")
    return {"acknowledged": True, "alert_id": alert_id}


@app.get("/stream")
async def stream():
    """
    Server-Sent Events (SSE) endpoint.

    Streams anomaly alerts in real time as they are detected.
    Connect with:  curl -N http://localhost:8000/stream
    """
    async def event_generator() -> AsyncGenerator[str, None]:
        # Send a heartbeat immediately so the client knows the connection is live
        yield "event: connected\ndata: {\"status\": \"connected\"}\n\n"
        while True:
            try:
                alert_dict = await asyncio.wait_for(_sse_queue.get(), timeout=15.0)
                data = json.dumps(alert_dict)
                yield f"event: anomaly\ndata: {data}\n\n"
            except asyncio.TimeoutError:
                # Heartbeat to keep connection alive
                yield "event: heartbeat\ndata: {}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# Demo endpoint: generate and detect on synthetic data
# ---------------------------------------------------------------------------

@app.post("/demo")
def demo(n_samples: int = Query(500, ge=100, le=5000)):
    """
    Generate a synthetic time series, inject anomalies, and run detection.
    Useful for quick end-to-end testing without providing your own data.
    """
    df, true_labels = build_default_dataset(n_samples=n_samples)
    values = df["value"].to_numpy()
    timestamps = df["timestamp"].to_numpy()

    detector = get_detector()
    am = get_alert_manager()
    am.clear()

    results = detector.detect(values, timestamps=timestamps)
    alerts = am.process_batch(results)

    return {
        "n_samples": n_samples,
        "n_injected_anomalies": int(true_labels.sum()),
        "n_detected_anomalies": sum(r.is_anomaly for r in results),
        "alerts_emitted": len(alerts),
        "series": [
            {"timestamp": str(ts), "value": float(v), "is_anomaly": bool(lbl)}
            for ts, v, lbl in zip(
                df["timestamp"].tolist(), values.tolist(), true_labels.tolist()
            )
        ][:200],  # truncate for response size
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=False)
