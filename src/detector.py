"""
Sliding window detection engine.

The SlidingWindowDetector orchestrates the full detection pipeline:
  1. Extract features from each window (FeatureExtractor).
  2. Score / classify windows using a fitted model.
  3. Map window-level predictions back to sample-level labels.
  4. Emit DetectionResult objects for downstream consumers (alerts, API).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, List, Optional, Tuple

import numpy as np
import pandas as pd

from .features import FeatureExtractor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class DetectionResult:
    """Result for a single detection window."""

    window_idx: int
    sample_idx: int          # index of the last sample in the window
    timestamp: Optional[pd.Timestamp]
    score: float             # anomaly score (higher = more anomalous)
    is_anomaly: bool
    latency_ms: float        # wall-clock time to score this window
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Main detector
# ---------------------------------------------------------------------------

class SlidingWindowDetector:
    """
    Sliding window detection engine.

    Supports three model types via a unified duck-typed interface:
      - IsolationForestDetector  (uses feature_matrix)
      - LSTMAutoencoderDetector  (uses raw windows)
      - EnsembleDetector         (uses both)

    Parameters
    ----------
    model : fitted detector object
        Must expose `predict(...)` and `score_samples(...)`.
    window_size : int
        Number of samples per window.
    step : int
        Stride between consecutive windows.
    feature_extractor : FeatureExtractor | None
        If None, a default extractor is created.
    model_type : "if" | "lstm" | "ensemble"
        Controls which arguments are forwarded to the model.
    """

    def __init__(
        self,
        model: Any,
        window_size: int = 50,
        step: int = 1,
        feature_extractor: Optional[FeatureExtractor] = None,
        model_type: str = "ensemble",
    ) -> None:
        self.model = model
        self.window_size = window_size
        self.step = step
        self.feature_extractor = feature_extractor or FeatureExtractor(
            window_size=window_size
        )
        self.model_type = model_type

    # ------------------------------------------------------------------
    # Batch detection
    # ------------------------------------------------------------------

    def detect(
        self,
        values: np.ndarray,
        timestamps: Optional[np.ndarray] = None,
    ) -> List[DetectionResult]:
        """
        Run detection over an entire time series.

        Parameters
        ----------
        values : 1-D array of float
        timestamps : optional array of pd.Timestamp

        Returns
        -------
        List[DetectionResult] — one per window.
        """
        n = len(values)
        if n < self.window_size:
            logger.warning("Series shorter than window_size; no detection performed.")
            return []

        # Build windows and features
        starts = np.arange(0, n - self.window_size + 1, self.step)
        windows = np.stack([values[i : i + self.window_size] for i in starts])
        feature_matrix = self.feature_extractor.transform(values, step=self.step)

        # Score
        t0 = time.perf_counter()
        scores, labels = self._score_and_label(feature_matrix, windows)
        total_ms = (time.perf_counter() - t0) * 1000
        per_window_ms = total_ms / max(len(starts), 1)

        results: List[DetectionResult] = []
        for i, (start, score, label) in enumerate(zip(starts, scores, labels)):
            sample_idx = int(start + self.window_size - 1)
            ts = timestamps[sample_idx] if timestamps is not None else None
            results.append(
                DetectionResult(
                    window_idx=i,
                    sample_idx=sample_idx,
                    timestamp=ts,
                    score=float(score),
                    is_anomaly=bool(label),
                    latency_ms=per_window_ms,
                )
            )

        n_anomalies = int(sum(r.is_anomaly for r in results))
        logger.info(
            "Detected %d anomalies in %d windows (%.2f ms/window).",
            n_anomalies,
            len(results),
            per_window_ms,
        )
        return results

    # ------------------------------------------------------------------
    # Streaming / online detection
    # ------------------------------------------------------------------

    def stream_detect(
        self,
        values: np.ndarray,
        timestamps: Optional[np.ndarray] = None,
    ) -> Generator[DetectionResult, None, None]:
        """
        Yield DetectionResult objects one window at a time (for SSE streaming).
        """
        n = len(values)
        for i, start in enumerate(range(0, n - self.window_size + 1, self.step)):
            window = values[start : start + self.window_size]
            feat = self.feature_extractor.transform_window(window).reshape(1, -1)

            t0 = time.perf_counter()
            score, label = self._score_and_label_single(feat, window.reshape(1, -1))
            latency_ms = (time.perf_counter() - t0) * 1000

            sample_idx = start + self.window_size - 1
            ts = timestamps[sample_idx] if timestamps is not None else None

            yield DetectionResult(
                window_idx=i,
                sample_idx=sample_idx,
                timestamp=ts,
                score=float(score),
                is_anomaly=bool(label),
                latency_ms=latency_ms,
            )

    # ------------------------------------------------------------------
    # Sample-level label alignment
    # ------------------------------------------------------------------

    def to_sample_labels(
        self,
        results: List[DetectionResult],
        n_samples: int,
    ) -> np.ndarray:
        """
        Convert window-level DetectionResults to a per-sample boolean array.

        A sample is labelled anomalous if *any* window covering it is anomalous.
        """
        labels = np.zeros(n_samples, dtype=bool)
        for r in results:
            if r.is_anomaly:
                start = r.sample_idx - self.window_size + 1
                labels[max(0, start) : r.sample_idx + 1] = True
        return labels

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _score_and_label(
        self,
        feature_matrix: np.ndarray,
        windows: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.model_type == "if":
            scores = self.model.score_samples(feature_matrix)
            labels = self.model.predict(feature_matrix)
        elif self.model_type == "lstm":
            scores = self.model.score_samples(windows)
            labels = self.model.predict(windows)
        else:  # ensemble
            scores = self.model.score_samples(feature_matrix, windows)
            labels = self.model.predict(feature_matrix, windows)
        return scores, labels

    def _score_and_label_single(
        self,
        feat: np.ndarray,
        window: np.ndarray,
    ) -> Tuple[float, int]:
        scores, labels = self._score_and_label(feat, window)
        return float(scores[0]), int(labels[0])
