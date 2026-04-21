"""
Synthetic time series generator with configurable anomaly injection.

Supports multiple anomaly types:
  - point:   single-sample spike or dip
  - contextual: value that is anomalous only in context (level shift)
  - collective: short subsequence with abnormal pattern
  - trend:   sudden change in slope
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class AnomalyConfig:
    """Configuration for a single injected anomaly."""

    anomaly_type: str = "point"          # point | contextual | collective | trend
    start_idx: Optional[int] = None      # None = random placement
    duration: int = 1                    # number of samples (for collective/trend)
    magnitude: float = 5.0              # multiplier of local std
    direction: str = "both"             # up | down | both


@dataclass
class GeneratorConfig:
    """Full configuration for the synthetic time series generator."""

    n_samples: int = 2000
    sampling_rate_hz: float = 1.0        # samples per second
    base_frequency: float = 0.05         # Hz of the main sinusoidal component
    noise_std: float = 0.3
    trend_slope: float = 0.001
    seasonality_periods: List[float] = field(default_factory=lambda: [50, 200])
    seasonality_amplitudes: List[float] = field(default_factory=lambda: [1.0, 0.5])
    anomalies: List[AnomalyConfig] = field(default_factory=list)
    random_seed: int = 42


class TimeSeriesGenerator:
    """
    Generates a realistic synthetic time series with optional injected anomalies.

    The base signal is composed of:
      - A linear trend
      - Multiple sinusoidal seasonality components
      - Gaussian noise

    Anomalies are injected deterministically at specified (or random) positions
    and labelled in the returned DataFrame.
    """

    def __init__(self, config: GeneratorConfig) -> None:
        self.config = config
        self._rng = np.random.default_rng(config.random_seed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Generate the time series.

        Returns
        -------
        df : pd.DataFrame
            Columns: timestamp, value
        labels : np.ndarray[bool]
            True where an anomaly was injected.
        """
        cfg = self.config
        t = np.arange(cfg.n_samples) / cfg.sampling_rate_hz

        # Base signal
        signal = self._build_base_signal(t)

        # Labels array
        labels = np.zeros(cfg.n_samples, dtype=bool)

        # Inject anomalies
        for anomaly in cfg.anomalies:
            signal, labels = self._inject_anomaly(signal, labels, anomaly)

        timestamps = pd.date_range(
            start="2024-01-01", periods=cfg.n_samples, freq=f"{int(1 / cfg.sampling_rate_hz)}s"
        )
        df = pd.DataFrame({"timestamp": timestamps, "value": signal})
        return df, labels

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_base_signal(self, t: np.ndarray) -> np.ndarray:
        cfg = self.config
        signal = cfg.trend_slope * t
        for period, amp in zip(cfg.seasonality_periods, cfg.seasonality_amplitudes):
            signal += amp * np.sin(2 * np.pi * t / period)
        signal += cfg.noise_std * self._rng.standard_normal(len(t))
        return signal

    def _inject_anomaly(
        self,
        signal: np.ndarray,
        labels: np.ndarray,
        anomaly: AnomalyConfig,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = len(signal)
        local_std = float(np.std(signal))

        # Determine start index
        if anomaly.start_idx is not None:
            start = int(anomaly.start_idx)
        else:
            max_start = n - anomaly.duration - 1
            start = int(self._rng.integers(10, max(11, max_start)))

        end = min(start + anomaly.duration, n)

        # Determine direction
        if anomaly.direction == "up":
            sign = 1.0
        elif anomaly.direction == "down":
            sign = -1.0
        else:
            sign = float(self._rng.choice([-1.0, 1.0]))

        delta = sign * anomaly.magnitude * local_std

        if anomaly.anomaly_type == "point":
            signal[start] += delta
            labels[start] = True

        elif anomaly.anomaly_type == "contextual":
            # Level shift for the duration
            signal[start:end] += delta * 0.6
            labels[start:end] = True

        elif anomaly.anomaly_type == "collective":
            # Oscillating burst
            burst = delta * np.sin(np.linspace(0, 4 * np.pi, end - start))
            signal[start:end] += burst
            labels[start:end] = True

        elif anomaly.anomaly_type == "trend":
            # Sudden slope change
            ramp = np.linspace(0, delta, n - start)
            signal[start:] += ramp
            labels[start:end] = True

        return signal, labels


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def build_default_dataset(
    n_samples: int = 2000,
    anomaly_fraction: float = 0.04,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Build a ready-to-use dataset with a realistic mix of anomaly types.

    Parameters
    ----------
    n_samples : int
        Total number of time steps.
    anomaly_fraction : float
        Approximate fraction of anomalous samples (used to scale magnitudes).
    random_seed : int
        Reproducibility seed.

    Returns
    -------
    df : pd.DataFrame  (timestamp, value)
    labels : np.ndarray[bool]
    """
    rng = np.random.default_rng(random_seed)
    n_anomalies = max(4, int(n_samples * anomaly_fraction / 5))

    anomalies: List[AnomalyConfig] = []

    # Point anomalies
    for _ in range(n_anomalies):
        anomalies.append(
            AnomalyConfig(
                anomaly_type="point",
                start_idx=int(rng.integers(50, n_samples - 50)),
                magnitude=float(rng.uniform(4.0, 7.0)),
                direction="both",
            )
        )

    # Contextual (level-shift) anomalies
    for _ in range(max(2, n_anomalies // 2)):
        anomalies.append(
            AnomalyConfig(
                anomaly_type="contextual",
                start_idx=int(rng.integers(50, n_samples - 100)),
                duration=int(rng.integers(5, 15)),
                magnitude=float(rng.uniform(3.0, 5.0)),
                direction="both",
            )
        )

    # Collective anomalies
    for _ in range(max(2, n_anomalies // 2)):
        anomalies.append(
            AnomalyConfig(
                anomaly_type="collective",
                start_idx=int(rng.integers(50, n_samples - 60)),
                duration=int(rng.integers(10, 25)),
                magnitude=float(rng.uniform(3.0, 5.0)),
                direction="both",
            )
        )

    cfg = GeneratorConfig(
        n_samples=n_samples,
        anomalies=anomalies,
        random_seed=random_seed,
    )
    gen = TimeSeriesGenerator(cfg)
    return gen.generate()
