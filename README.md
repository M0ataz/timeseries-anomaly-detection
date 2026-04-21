# Time Series Anomaly Detection

[![CI](https://github.com/M0ataz/timeseries-anomaly-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/M0ataz/timeseries-anomaly-detection/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)

A production-ready time series anomaly detection system that combines the speed of **Isolation Forest** with the deep sequence-learning capabilities of an **LSTM Autoencoder** in a two-stage ensemble pipeline.

---

## Table of Contents

- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Quickstart (Docker)](#quickstart-docker)
- [Local Development](#local-development)
- [API Reference](#api-reference)
- [Benchmark Results](#benchmark-results)
- [Configuration](#configuration)
- [License](#license)

---

## Architecture

The system is built around a **sliding window detection engine** that processes time series data in configurable windows. Each window passes through two stages:

1. **Isolation Forest (Stage 1 — Screening)**: A fast, tree-based anomaly detector that flags candidate windows in O(n log n) time using hand-crafted features (rolling statistics, FFT spectral features, autocorrelation lags).

2. **LSTM Autoencoder (Stage 2 — Confirmation)**: A PyTorch sequence-to-sequence model that reconstructs each window. Windows with high reconstruction error (above a percentile-based threshold learned during training) are confirmed as anomalies.

3. **Ensemble Voting**: In `hard` mode, a window is anomalous only when both models agree (AND logic, maximising precision). In `soft` mode, either model can flag a window (OR logic, maximising recall).

4. **Alert Manager**: Confirmed anomalies are routed through a thread-safe alert manager that assigns severity levels (Low / Medium / High) based on normalised anomaly scores, enforces a cooldown period to prevent alert storms, and deduplicates overlapping detections.

```
Raw Time Series
      │
      ▼
┌─────────────────────────┐
│  Sliding Window Engine  │  window_size=50, step=5
└────────────┬────────────┘
             │
      ┌──────┴──────┐
      │             │
      ▼             ▼
┌──────────┐  ┌──────────────────┐
│ Features │  │   Raw Windows    │
│ (IF)     │  │   (LSTM AE)      │
└────┬─────┘  └────────┬─────────┘
     │                 │
     ▼                 ▼
┌──────────┐  ┌──────────────────┐
│Isolation │  │ LSTM Autoencoder │
│ Forest   │  │ (Reconstruction) │
└────┬─────┘  └────────┬─────────┘
     │                 │
     └────────┬────────┘
              │
              ▼
       ┌─────────────┐
       │  Ensemble   │  hard (AND) / soft (OR)
       └──────┬──────┘
              │
              ▼
       ┌─────────────┐
       │Alert Manager│  severity + cooldown
       └──────┬──────┘
              │
    ┌─────────┼─────────┐
    ▼         ▼         ▼
  REST API  SSE Stream Dashboard
```

---

## Project Structure

```text
timeseries-anomaly-detection/
├── src/
│   ├── __init__.py
│   ├── generator.py          # Synthetic time series with injected anomalies
│   ├── features.py           # Rolling stats, FFT features, lag features
│   ├── models/
│   │   ├── __init__.py
│   │   ├── isolation_forest.py   # Isolation Forest detector
│   │   ├── lstm_autoencoder.py   # PyTorch LSTM autoencoder
│   │   └── ensemble.py           # Two-stage ensemble with voting
│   ├── detector.py           # Sliding window detection engine
│   ├── alerts.py             # Alert manager: cooldown, severity, dedup
│   └── train.py              # Training & benchmarking script
├── api/
│   └── app.py                # FastAPI: POST /detect, GET /alerts, SSE /stream
├── dashboard/
│   └── app.py                # Streamlit: live anomaly visualisation
├── tests/
│   └── test_core.py          # Pytest test suite
├── models/                   # Saved model artefacts (auto-generated)
├── .github/
│   └── workflows/
│       └── ci.yml            # GitHub Actions CI pipeline
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Quickstart (Docker)

The easiest way to run the full system is with Docker Compose:

```bash
git clone https://github.com/M0ataz/timeseries-anomaly-detection.git
cd timeseries-anomaly-detection
docker-compose up --build
```

This starts two services:

| Service   | URL                                    | Description                  |
|-----------|----------------------------------------|------------------------------|
| API       | http://localhost:8000/docs             | FastAPI interactive docs      |
| Dashboard | http://localhost:8501                  | Streamlit live visualisation  |

---

## Local Development

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train Models and Generate Benchmark

```bash
python -m src.train --n-samples 2000 --epochs 30 --save-dir models/
```

This generates a synthetic dataset, trains all three models (IF, LSTM AE, Ensemble), saves artefacts to `models/`, and writes `models/benchmark.json`.

### 3. Run the API Server

```bash
uvicorn api.app:app --reload --port 8000
```

### 4. Run the Streamlit Dashboard

```bash
streamlit run dashboard/app.py
```

### 5. Run Tests

```bash
pytest tests/ -v
```

---

## API Reference

### `POST /detect`

Run anomaly detection on a provided time series.

**Request body:**

```json
{
  "values": [1.2, 0.8, 1.5, 9.3, 1.1, ...],
  "timestamps": ["2024-01-01T00:00:00", ...],
  "window_size": 50,
  "step": 5
}
```

**Response:**

```json
{
  "n_windows": 391,
  "n_anomalies": 12,
  "anomaly_rate": 0.0307,
  "avg_latency_ms": 0.19,
  "alerts_emitted": 3,
  "detections": [...]
}
```

### `GET /alerts`

Retrieve stored alerts with optional filtering.

| Parameter      | Type    | Description                         |
|----------------|---------|-------------------------------------|
| `severity`     | string  | Filter by `low`, `medium`, `high`   |
| `limit`        | int     | Maximum number of results (≤ 500)   |
| `acknowledged` | bool    | Filter by acknowledgement status    |

### `GET /alerts/{alert_id}/acknowledge`

Mark a specific alert as acknowledged.

### `GET /stream`

Server-Sent Events (SSE) stream. Connect with:

```bash
curl -N http://localhost:8000/stream
```

Events are emitted as `event: anomaly` with a JSON payload whenever a new alert is confirmed.

### `POST /demo`

Generate a synthetic time series, inject anomalies, and run detection end-to-end. Useful for testing without providing your own data.

### `GET /health` / `GET /metrics`

Health check and summary statistics.

---

## Benchmark Results

Benchmarks were run on a 2,000-sample synthetic dataset with a 50-sample window and step of 5 (391 windows total). The dataset contains a mix of point, contextual, and collective anomalies (~55% of windows contain at least one anomalous sample).

> **Note:** The LSTM Autoencoder is trained for 30 epochs on CPU. GPU training would significantly improve both speed and recall. The ensemble uses `soft` (OR) voting in the benchmark to demonstrate maximum coverage.

| Model                  | Precision | Recall | F1 Score | Train Time (ms) | Latency (ms/win) |
|------------------------|-----------|--------|----------|-----------------|------------------|
| Isolation Forest       | 1.0000    | 0.1468 | 0.2560   | ~350            | **0.06**         |
| LSTM Autoencoder       | 1.0000    | 0.0917 | 0.1681   | ~12,500         | 0.14             |
| **Ensemble (soft OR)** | **1.0000**| **0.2294** | **0.3731** | ~9,500    | 0.20             |

**Key observations:**

The Isolation Forest achieves perfect precision on this dataset because the injected anomalies are well-separated in feature space, but its recall is limited by the fixed contamination parameter. The LSTM Autoencoder, trained for only 30 epochs on CPU, achieves similar precision but lower recall due to the conservative percentile-based threshold. The ensemble (soft OR voting) combines both models to achieve the highest recall and F1 score while maintaining perfect precision, demonstrating the complementary nature of the two approaches. With GPU training and more epochs, the LSTM Autoencoder's recall would improve substantially, further boosting the ensemble's performance.

---

## Configuration

Environment variables for the API server:

| Variable           | Default | Description                              |
|--------------------|---------|------------------------------------------|
| `WINDOW_SIZE`      | `50`    | Sliding window size in samples           |
| `STEP`             | `5`     | Step between consecutive windows         |
| `COOLDOWN_SECONDS` | `30`    | Minimum seconds between alerts           |
| `MODEL_DIR`        | `models/` | Directory containing saved model files |

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
