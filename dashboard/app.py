"""
Streamlit dashboard for live time series anomaly visualisation.

Features
--------
- Sidebar controls: dataset size, window size, step, model type, epochs
- Live time series chart with anomaly markers overlaid
- Alert table with severity colour-coding
- Benchmark comparison bar chart (Precision / Recall / F1)
- Auto-refresh toggle for simulated live streaming
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import f1_score, precision_score, recall_score

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.generator import build_default_dataset
from src.features import FeatureExtractor
from src.models.isolation_forest import IsolationForestDetector
from src.models.lstm_autoencoder import LSTMAutoencoderDetector
from src.models.ensemble import EnsembleDetector
from src.detector import SlidingWindowDetector
from src.alerts import AlertManager, Severity

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Anomaly Detection Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Configuration")

n_samples = st.sidebar.slider("Dataset size", 500, 5000, 2000, step=100)
window_size = st.sidebar.slider("Window size", 20, 200, 50, step=10)
step = st.sidebar.slider("Step size", 1, 20, 5)
model_choice = st.sidebar.selectbox(
    "Model", ["Ensemble (IF + LSTM)", "Isolation Forest only", "LSTM AE only"]
)
lstm_epochs = st.sidebar.slider("LSTM epochs", 5, 50, 20, step=5)
cooldown = st.sidebar.slider("Alert cooldown (s)", 0, 300, 30, step=10)
random_seed = st.sidebar.number_input("Random seed", value=42, step=1)
run_btn = st.sidebar.button("▶ Run Detection", type="primary")
auto_refresh = st.sidebar.checkbox("Auto-refresh (5 s)", value=False)

# ---------------------------------------------------------------------------
# Helper: window-level label aggregation
# ---------------------------------------------------------------------------

def window_labels(labels: np.ndarray, ws: int, s: int) -> np.ndarray:
    n = len(labels)
    return np.array(
        [int(labels[i : i + ws].any()) for i in range(0, n - ws + 1, s)]
    )


# ---------------------------------------------------------------------------
# Helper: train + detect
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def run_pipeline(n_samples, window_size, step, model_choice, lstm_epochs, random_seed):
    df, true_labels = build_default_dataset(n_samples=n_samples, random_seed=random_seed)
    values = df["value"].to_numpy()
    timestamps = df["timestamp"].to_numpy()

    extractor = FeatureExtractor(window_size=window_size)
    feature_matrix = extractor.transform(values, step=step)
    n = len(values)
    windows = np.stack(
        [values[i : i + window_size] for i in range(0, n - window_size + 1, step)]
    )
    y_true_win = window_labels(true_labels, window_size, step)

    results_by_model = {}
    metrics_by_model = {}

    for mname, mtype in [
        ("IsolationForest", "if"),
        ("LSTMAutoencoder", "lstm"),
        ("Ensemble", "ensemble"),
    ]:
        if_det = IsolationForestDetector(contamination=0.05, random_state=42)
        lstm_det = LSTMAutoencoderDetector(
            window_size=window_size, epochs=lstm_epochs, batch_size=64
        )

        if mtype == "if":
            if_det.fit(feature_matrix)
            preds = if_det.predict(feature_matrix)
            model = if_det
        elif mtype == "lstm":
            lstm_det.fit(windows)
            preds = lstm_det.predict(windows)
            model = lstm_det
        else:
            ens = EnsembleDetector(
                if_detector=IsolationForestDetector(contamination=0.05),
                lstm_detector=LSTMAutoencoderDetector(
                    window_size=window_size, epochs=lstm_epochs, batch_size=64
                ),
                mode="hard",
            )
            ens.fit(feature_matrix, windows)
            preds = ens.predict(feature_matrix, windows)
            model = ens

        metrics_by_model[mname] = {
            "precision": precision_score(y_true_win, preds, zero_division=0),
            "recall": recall_score(y_true_win, preds, zero_division=0),
            "f1": f1_score(y_true_win, preds, zero_division=0),
        }

        # Build detector for the selected model
        if mname == _model_key(model_choice):
            detector = SlidingWindowDetector(
                model=model,
                window_size=window_size,
                step=step,
                model_type=mtype,
            )
            am = AlertManager(cooldown_seconds=0)  # no cooldown for demo
            det_results = detector.detect(values, timestamps=timestamps)
            alerts = am.process_batch(det_results)
            results_by_model["selected"] = (det_results, alerts, df, true_labels)

    return results_by_model, metrics_by_model, df, true_labels


def _model_key(choice: str) -> str:
    if "Isolation" in choice:
        return "IsolationForest"
    if "LSTM" in choice:
        return "LSTMAutoencoder"
    return "Ensemble"


# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------

st.title("🔍 Time Series Anomaly Detection Dashboard")
st.markdown(
    "Real-time anomaly detection using **Isolation Forest** + **LSTM Autoencoder** ensemble."
)

if auto_refresh:
    time.sleep(5)
    st.rerun()

if run_btn or "pipeline_results" in st.session_state:
    if run_btn:
        with st.spinner("Training models and running detection …"):
            pipeline_out = run_pipeline(
                n_samples, window_size, step, model_choice, lstm_epochs, random_seed
            )
        st.session_state["pipeline_results"] = pipeline_out

    results_by_model, metrics_by_model, df, true_labels = st.session_state[
        "pipeline_results"
    ]
    det_results, alerts, df, true_labels = results_by_model["selected"]

    values = df["value"].to_numpy()
    timestamps = df["timestamp"].to_numpy()

    # ------------------------------------------------------------------ #
    # KPI row
    # ------------------------------------------------------------------ #
    n_anomalies = sum(r.is_anomaly for r in det_results)
    n_injected = int(true_labels.sum())
    avg_lat = float(np.mean([r.latency_ms for r in det_results])) if det_results else 0.0
    mkey = _model_key(model_choice)
    f1 = metrics_by_model[mkey]["f1"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Windows", len(det_results))
    col2.metric("Anomalies Detected", n_anomalies)
    col3.metric("Avg Latency (ms/win)", f"{avg_lat:.3f}")
    col4.metric(f"F1 Score ({mkey})", f"{f1:.3f}")

    st.divider()

    # ------------------------------------------------------------------ #
    # Time series chart
    # ------------------------------------------------------------------ #
    st.subheader("📈 Time Series with Anomaly Markers")

    # Build per-sample anomaly flag from window results
    sample_anomaly = np.zeros(len(values), dtype=bool)
    for r in det_results:
        if r.is_anomaly:
            start = max(0, r.sample_idx - window_size + 1)
            sample_anomaly[start : r.sample_idx + 1] = True

    fig = go.Figure()

    # Normal signal
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=values,
            mode="lines",
            name="Signal",
            line=dict(color="#4C9BE8", width=1.2),
        )
    )

    # Ground truth anomalies (shaded)
    gt_idx = np.where(true_labels)[0]
    if len(gt_idx):
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"].iloc[gt_idx],
                y=values[gt_idx],
                mode="markers",
                name="Injected Anomaly",
                marker=dict(color="orange", size=5, symbol="circle-open"),
            )
        )

    # Detected anomalies
    det_idx = np.where(sample_anomaly)[0]
    if len(det_idx):
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"].iloc[det_idx],
                y=values[det_idx],
                mode="markers",
                name="Detected Anomaly",
                marker=dict(color="red", size=6, symbol="x"),
            )
        )

    fig.update_layout(
        height=400,
        margin=dict(l=0, r=0, t=30, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        xaxis_title="Time",
        yaxis_title="Value",
        hovermode="x unified",
        template="plotly_dark",
    )
    st.plotly_chart(fig, use_container_width=True)

    # ------------------------------------------------------------------ #
    # Benchmark comparison
    # ------------------------------------------------------------------ #
    st.subheader("📊 Model Benchmark Comparison")

    bench_df = pd.DataFrame(metrics_by_model).T.reset_index()
    bench_df.columns = ["Model", "Precision", "Recall", "F1"]

    fig2 = go.Figure()
    for metric, colour in [("Precision", "#4C9BE8"), ("Recall", "#F4A261"), ("F1", "#2EC4B6")]:
        fig2.add_trace(
            go.Bar(
                name=metric,
                x=bench_df["Model"],
                y=bench_df[metric],
                marker_color=colour,
                text=bench_df[metric].apply(lambda v: f"{v:.3f}"),
                textposition="outside",
            )
        )

    fig2.update_layout(
        barmode="group",
        height=350,
        yaxis=dict(range=[0, 1.15], title="Score"),
        margin=dict(l=0, r=0, t=30, b=0),
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig2, use_container_width=True)

    # ------------------------------------------------------------------ #
    # Anomaly score distribution
    # ------------------------------------------------------------------ #
    st.subheader("🎯 Anomaly Score Distribution")
    scores = np.array([r.score for r in det_results])
    score_labels = np.array([r.is_anomaly for r in det_results])

    fig3 = go.Figure()
    fig3.add_trace(
        go.Histogram(
            x=scores[~score_labels],
            name="Normal",
            nbinsx=50,
            marker_color="#4C9BE8",
            opacity=0.7,
        )
    )
    fig3.add_trace(
        go.Histogram(
            x=scores[score_labels],
            name="Anomaly",
            nbinsx=50,
            marker_color="red",
            opacity=0.7,
        )
    )
    fig3.update_layout(
        barmode="overlay",
        height=300,
        xaxis_title="Anomaly Score",
        yaxis_title="Count",
        margin=dict(l=0, r=0, t=30, b=0),
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig3, use_container_width=True)

    # ------------------------------------------------------------------ #
    # Alert table
    # ------------------------------------------------------------------ #
    st.subheader("🚨 Detection Results (top 50 anomalous windows)")

    anomalous = [r for r in det_results if r.is_anomaly][:50]
    if anomalous:
        rows = []
        for r in anomalous:
            # Assign severity based on score quantile
            q = float(np.searchsorted(np.sort(scores), r.score) / max(len(scores), 1))
            if q >= 0.9:
                sev = "🔴 HIGH"
            elif q >= 0.6:
                sev = "🟡 MEDIUM"
            else:
                sev = "🟢 LOW"
            rows.append(
                {
                    "Window": r.window_idx,
                    "Sample": r.sample_idx,
                    "Timestamp": str(r.timestamp)[:19] if r.timestamp else "—",
                    "Score": f"{r.score:.4f}",
                    "Severity": sev,
                    "Latency (ms)": f"{r.latency_ms:.3f}",
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No anomalies detected.")

else:
    st.info(
        "Configure the parameters in the sidebar and click **▶ Run Detection** to start."
    )
    st.markdown(
        """
        ### How it works

        1. A synthetic time series is generated with injected point, contextual, and collective anomalies.
        2. A sliding window extracts rolling statistics, FFT features, and lag features.
        3. **Isolation Forest** quickly screens candidate anomalies.
        4. **LSTM Autoencoder** confirms detections via reconstruction error.
        5. The ensemble combines both models using hard-voting (AND logic).
        6. An alert manager deduplicates and severity-ranks confirmed anomalies.
        """
    )
