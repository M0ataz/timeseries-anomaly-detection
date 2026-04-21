"""
Training and benchmarking script.

Usage
-----
    python -m src.train [--n-samples 2000] [--epochs 30] [--save-dir models/]

Outputs
-------
  - Trained model artefacts in <save_dir>/
  - Benchmark metrics printed to stdout and saved to benchmark.json
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score

from .generator import build_default_dataset
from .features import FeatureExtractor
from .models.isolation_forest import IsolationForestDetector
from .models.lstm_autoencoder import LSTMAutoencoderDetector
from .models.ensemble import EnsembleDetector
from .detector import SlidingWindowDetector

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def window_labels(labels: np.ndarray, window_size: int, step: int) -> np.ndarray:
    """Aggregate sample-level labels to window-level (any anomaly in window → 1)."""
    n = len(labels)
    out = []
    for start in range(0, n - window_size + 1, step):
        out.append(int(labels[start : start + window_size].any()))
    return np.array(out)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, name: str) -> dict:
    p = precision_score(y_true, y_pred, zero_division=0)
    r = recall_score(y_true, y_pred, zero_division=0)
    f = f1_score(y_true, y_pred, zero_division=0)
    logger.info(
        "[%s] Precision=%.4f  Recall=%.4f  F1=%.4f", name, p, r, f
    )
    return {"model": name, "precision": p, "recall": r, "f1": f}


def main(args: argparse.Namespace) -> None:
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # 1. Generate data
    # ------------------------------------------------------------------ #
    logger.info("Generating dataset (%d samples) …", args.n_samples)
    df, labels = build_default_dataset(n_samples=args.n_samples, random_seed=42)
    values = df["value"].to_numpy()

    WINDOW = args.window_size
    STEP = args.step

    # Window-level ground truth
    y_true = window_labels(labels, WINDOW, STEP)

    # Feature extraction
    extractor = FeatureExtractor(window_size=WINDOW)
    logger.info("Extracting features …")
    feature_matrix = extractor.transform(values, step=STEP)

    # Raw windows
    n = len(values)
    windows = np.stack(
        [values[i : i + WINDOW] for i in range(0, n - WINDOW + 1, STEP)]
    )

    # ------------------------------------------------------------------ #
    # 2. Train & evaluate Isolation Forest
    # ------------------------------------------------------------------ #
    logger.info("Training Isolation Forest …")
    t0 = time.perf_counter()
    if_det = IsolationForestDetector(contamination=0.08, random_state=42)
    if_det.fit(feature_matrix)
    if_train_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    if_preds = if_det.predict(feature_matrix)
    if_infer_ms = (time.perf_counter() - t0) * 1000 / len(feature_matrix)

    if_metrics = evaluate(y_true, if_preds, "IsolationForest")
    if_metrics["train_ms"] = if_train_ms
    if_metrics["infer_ms_per_window"] = if_infer_ms
    if_det.save(save_dir / "isolation_forest.pkl")

    # ------------------------------------------------------------------ #
    # 3. Train & evaluate LSTM Autoencoder
    # ------------------------------------------------------------------ #
    logger.info("Training LSTM Autoencoder …")
    t0 = time.perf_counter()
    lstm_det = LSTMAutoencoderDetector(
        window_size=WINDOW,
        hidden_size=64,
        num_layers=2,
        epochs=args.epochs,
        batch_size=64,
        threshold_sigma=2.0,
    )
    lstm_det.fit(windows)
    lstm_train_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    lstm_preds = lstm_det.predict(windows)
    lstm_infer_ms = (time.perf_counter() - t0) * 1000 / len(windows)

    lstm_metrics = evaluate(y_true, lstm_preds, "LSTMAutoencoder")
    lstm_metrics["train_ms"] = lstm_train_ms
    lstm_metrics["infer_ms_per_window"] = lstm_infer_ms
    lstm_det.save(save_dir / "lstm_autoencoder.pt")

    # ------------------------------------------------------------------ #
    # 4. Train & evaluate Ensemble
    # ------------------------------------------------------------------ #
    logger.info("Training Ensemble …")
    t0 = time.perf_counter()
    ens_det = EnsembleDetector(
        if_detector=IsolationForestDetector(contamination=0.08),
        lstm_detector=LSTMAutoencoderDetector(
            window_size=WINDOW, epochs=args.epochs, batch_size=64, threshold_sigma=2.0
        ),
        mode="soft",
    )
    ens_det.fit(feature_matrix, windows)
    ens_train_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    ens_preds = ens_det.predict(feature_matrix, windows)
    ens_infer_ms = (time.perf_counter() - t0) * 1000 / len(windows)

    ens_metrics = evaluate(y_true, ens_preds, "Ensemble")
    ens_metrics["train_ms"] = ens_train_ms
    ens_metrics["infer_ms_per_window"] = ens_infer_ms

    # ------------------------------------------------------------------ #
    # 5. Save benchmark results
    # ------------------------------------------------------------------ #
    benchmark = {
        "dataset": {
            "n_samples": args.n_samples,
            "window_size": WINDOW,
            "step": STEP,
            "n_windows": len(y_true),
            "anomaly_rate": float(y_true.mean()),
        },
        "results": [if_metrics, lstm_metrics, ens_metrics],
    }
    bench_path = save_dir / "benchmark.json"
    with open(bench_path, "w") as fh:
        json.dump(benchmark, fh, indent=2)
    logger.info("Benchmark saved to %s", bench_path)

    # Print summary table
    print("\n" + "=" * 65)
    print(f"{'Model':<22} {'Precision':>10} {'Recall':>8} {'F1':>8} {'ms/win':>8}")
    print("-" * 65)
    for m in benchmark["results"]:
        print(
            f"{m['model']:<22} {m['precision']:>10.4f} {m['recall']:>8.4f} "
            f"{m['f1']:>8.4f} {m['infer_ms_per_window']:>8.4f}"
        )
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and benchmark anomaly detectors")
    parser.add_argument("--n-samples", type=int, default=2000)
    parser.add_argument("--window-size", type=int, default=50)
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--save-dir", type=str, default="models/")
    main(parser.parse_args())
