"""
Ensemble detector: Isolation Forest flags candidates, LSTM Autoencoder confirms.

Strategy
--------
1. IsolationForest scores every window quickly.
2. Windows flagged by IF (score > IF threshold) are passed to the LSTM AE.
3. A window is confirmed anomalous only when *both* models agree.
   (Optionally a soft-voting mode is available via `mode="soft"`.)

This two-stage approach balances speed (IF is O(n log n)) with accuracy
(LSTM AE has lower false-positive rate on complex patterns).
"""

from __future__ import annotations

import logging
from typing import Literal, Optional

import numpy as np

from .isolation_forest import IsolationForestDetector
from .lstm_autoencoder import LSTMAutoencoderDetector

logger = logging.getLogger(__name__)


class EnsembleDetector:
    """
    Two-stage ensemble: IF (fast screening) → LSTM AE (confirmation).

    Parameters
    ----------
    if_detector : IsolationForestDetector
        Pre-constructed (not necessarily fitted) IF detector.
    lstm_detector : LSTMAutoencoderDetector
        Pre-constructed (not necessarily fitted) LSTM AE detector.
    mode : "hard" | "soft"
        - "hard": anomaly only when both models agree (AND logic).
        - "soft": anomaly when at least one model flags (OR logic).
    if_weight : float
        Weight for IF score in soft-voting normalised score (0–1).
    lstm_weight : float
        Weight for LSTM score in soft-voting normalised score (0–1).
    """

    def __init__(
        self,
        if_detector: Optional[IsolationForestDetector] = None,
        lstm_detector: Optional[LSTMAutoencoderDetector] = None,
        mode: Literal["hard", "soft"] = "hard",
        if_weight: float = 0.4,
        lstm_weight: float = 0.6,
    ) -> None:
        self.if_detector = if_detector or IsolationForestDetector()
        self.lstm_detector = lstm_detector or LSTMAutoencoderDetector()
        self.mode = mode
        self.if_weight = if_weight
        self.lstm_weight = lstm_weight
        self._is_fitted = False

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def fit(
        self,
        feature_matrix: np.ndarray,
        windows: np.ndarray,
    ) -> "EnsembleDetector":
        """
        Fit both sub-detectors.

        Parameters
        ----------
        feature_matrix : np.ndarray of shape (n_windows, n_features)
            Hand-crafted features for the IF model.
        windows : np.ndarray of shape (n_windows, window_size)
            Raw time series windows for the LSTM AE.
        """
        logger.info("Fitting Isolation Forest …")
        self.if_detector.fit(feature_matrix)

        logger.info("Fitting LSTM Autoencoder …")
        self.lstm_detector.fit(windows)

        self._is_fitted = True
        return self

    def predict(
        self,
        feature_matrix: np.ndarray,
        windows: np.ndarray,
    ) -> np.ndarray:
        """
        Predict anomaly labels.

        Returns
        -------
        labels : np.ndarray[int]  (1 = anomaly, 0 = normal)
        """
        self._check_fitted()
        if_labels = self.if_detector.predict(feature_matrix)
        lstm_labels = self.lstm_detector.predict(windows)

        if self.mode == "hard":
            return (if_labels & lstm_labels).astype(int)
        else:  # soft / OR
            return (if_labels | lstm_labels).astype(int)

    def score_samples(
        self,
        feature_matrix: np.ndarray,
        windows: np.ndarray,
    ) -> np.ndarray:
        """
        Return a combined anomaly score (higher = more anomalous).

        Scores from each model are min-max normalised before weighting.
        """
        self._check_fitted()
        if_scores = self.if_detector.score_samples(feature_matrix)
        lstm_scores = self.lstm_detector.score_samples(windows)

        if_norm = self._minmax(if_scores)
        lstm_norm = self._minmax(lstm_scores)

        return self.if_weight * if_norm + self.lstm_weight * lstm_norm

    def fit_predict(
        self,
        feature_matrix: np.ndarray,
        windows: np.ndarray,
    ) -> np.ndarray:
        return self.fit(feature_matrix, windows).predict(feature_matrix, windows)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _minmax(arr: np.ndarray) -> np.ndarray:
        lo, hi = arr.min(), arr.max()
        if hi == lo:
            return np.zeros_like(arr, dtype=np.float32)
        return ((arr - lo) / (hi - lo)).astype(np.float32)

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("EnsembleDetector has not been fitted. Call fit() first.")

    def __repr__(self) -> str:
        return (
            f"EnsembleDetector("
            f"mode={self.mode!r}, "
            f"if_weight={self.if_weight}, "
            f"lstm_weight={self.lstm_weight})"
        )
