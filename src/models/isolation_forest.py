"""
Isolation Forest–based anomaly detector.

Wraps scikit-learn's IsolationForest with a consistent interface:
  - fit(X)                  : train on feature matrix
  - predict(X)              : return binary labels (1 = anomaly)
  - score_samples(X)        : return anomaly scores (lower = more anomalous)
  - fit_predict(X)          : convenience method
  - save / load             : persist model to disk
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class IsolationForestDetector:
    """
    Isolation Forest anomaly detector with built-in feature scaling.

    Parameters
    ----------
    n_estimators : int
        Number of base estimators (trees).
    contamination : float | "auto"
        Expected fraction of anomalies in the training data.
    max_samples : int | "auto"
        Number of samples to draw for each tree.
    random_state : int
        Reproducibility seed.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        contamination: float = 0.08,
        max_samples: int | str = "auto",
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.max_samples = max_samples
        self.random_state = random_state

        self._scaler = StandardScaler()
        self._model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            max_samples=max_samples,
            random_state=random_state,
            n_jobs=-1,
        )
        self._is_fitted = False

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        """Fit the scaler and the Isolation Forest on feature matrix X."""
        X_scaled = self._scaler.fit_transform(X)
        self._model.fit(X_scaled)
        self._is_fitted = True
        logger.info("IsolationForestDetector fitted on %d samples.", len(X))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomaly labels.

        Returns
        -------
        labels : np.ndarray[int]
            1 where anomaly detected, 0 otherwise.
        """
        self._check_fitted()
        X_scaled = self._scaler.transform(X)
        raw = self._model.predict(X_scaled)   # sklearn: -1 anomaly, 1 normal
        return (raw == -1).astype(int)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Return anomaly scores.  Lower (more negative) = more anomalous.

        Scores are negated so that *higher* values indicate *more* anomalous
        behaviour, consistent with the LSTM autoencoder's reconstruction error.
        """
        self._check_fitted()
        X_scaled = self._scaler.transform(X)
        raw_scores = self._model.score_samples(X_scaled)   # negative of avg depth
        return -raw_scores   # flip: higher = more anomalous

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit and predict in one call."""
        return self.fit(X).predict(X)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Serialise the detector to a pickle file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump({"scaler": self._scaler, "model": self._model}, fh)
        logger.info("IsolationForestDetector saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "IsolationForestDetector":
        """Load a previously saved detector from disk."""
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        obj = cls.__new__(cls)
        obj._scaler = data["scaler"]
        obj._model = data["model"]
        obj._is_fitted = True
        logger.info("IsolationForestDetector loaded from %s", path)
        return obj

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("Detector has not been fitted yet. Call fit() first.")

    def __repr__(self) -> str:
        return (
            f"IsolationForestDetector("
            f"n_estimators={self.n_estimators}, "
            f"contamination={self.contamination})"
        )
