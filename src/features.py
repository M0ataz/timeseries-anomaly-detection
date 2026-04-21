"""
Feature engineering for time series anomaly detection.

Provides three families of features:
  1. Rolling statistics  – mean, std, min, max, skew, kurtosis, z-score
  2. FFT-based features  – dominant frequency, spectral entropy, power in bands
  3. Lag features        – auto-correlation at configurable lags

All functions operate on 1-D NumPy arrays (windows) and return flat feature
vectors suitable for scikit-learn estimators or PyTorch tensors.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis, skew
from scipy.signal import welch
from typing import List, Optional


# ---------------------------------------------------------------------------
# Rolling / window statistics
# ---------------------------------------------------------------------------

def rolling_stats(window: np.ndarray) -> np.ndarray:
    """
    Compute descriptive statistics over a single window.

    Returns a 1-D array: [mean, std, min, max, median, skewness, kurtosis, zscore_last]
    """
    if len(window) == 0:
        return np.zeros(8)

    mu = float(np.mean(window))
    sigma = float(np.std(window)) + 1e-8
    features = np.array(
        [
            mu,
            sigma,
            float(np.min(window)),
            float(np.max(window)),
            float(np.median(window)),
            float(skew(window)),
            float(kurtosis(window)),
            (window[-1] - mu) / sigma,   # z-score of the last sample
        ],
        dtype=np.float32,
    )
    return features


def rolling_stats_series(
    values: np.ndarray,
    window_size: int = 50,
    step: int = 1,
) -> np.ndarray:
    """
    Apply rolling_stats over a full time series using a sliding window.

    Returns shape (n_windows, 8).
    """
    n = len(values)
    indices = range(0, n - window_size + 1, step)
    out = np.stack([rolling_stats(values[i : i + window_size]) for i in indices])
    return out


# ---------------------------------------------------------------------------
# FFT / spectral features
# ---------------------------------------------------------------------------

def fft_features(window: np.ndarray, fs: float = 1.0, n_bands: int = 4) -> np.ndarray:
    """
    Compute spectral features from a window using Welch's method.

    Features:
      - dominant_freq        : frequency with highest power
      - spectral_entropy     : Shannon entropy of the normalised PSD
      - total_power          : sum of PSD
      - band_power[0..n_bands-1]: power in equally-spaced frequency bands

    Returns a 1-D array of length 3 + n_bands.
    """
    if len(window) < 4:
        return np.zeros(3 + n_bands, dtype=np.float32)

    nperseg = min(len(window), 64)
    freqs, psd = welch(window, fs=fs, nperseg=nperseg)

    # Dominant frequency
    dominant_freq = float(freqs[np.argmax(psd)])

    # Spectral entropy
    psd_norm = psd / (psd.sum() + 1e-12)
    spectral_entropy = float(-np.sum(psd_norm * np.log2(psd_norm + 1e-12)))

    # Total power
    total_power = float(psd.sum())

    # Band powers
    band_edges = np.linspace(freqs[0], freqs[-1], n_bands + 1)
    band_powers = []
    for k in range(n_bands):
        mask = (freqs >= band_edges[k]) & (freqs < band_edges[k + 1])
        band_powers.append(float(psd[mask].sum()) if mask.any() else 0.0)

    features = np.array(
        [dominant_freq, spectral_entropy, total_power] + band_powers,
        dtype=np.float32,
    )
    return features


# ---------------------------------------------------------------------------
# Lag / autocorrelation features
# ---------------------------------------------------------------------------

def lag_features(window: np.ndarray, lags: Optional[List[int]] = None) -> np.ndarray:
    """
    Compute autocorrelation at specified lags.

    Parameters
    ----------
    window : 1-D array
    lags   : list of integer lags; defaults to [1, 2, 5, 10]

    Returns a 1-D array of length len(lags).
    """
    if lags is None:
        lags = [1, 2, 5, 10]

    n = len(window)
    mu = np.mean(window)
    var = np.var(window) + 1e-12
    centered = window - mu

    acf_values = []
    for lag in lags:
        if lag >= n:
            acf_values.append(0.0)
        else:
            acf = float(np.mean(centered[lag:] * centered[: n - lag]) / var)
            acf_values.append(acf)

    return np.array(acf_values, dtype=np.float32)


# ---------------------------------------------------------------------------
# Combined feature extractor
# ---------------------------------------------------------------------------

class FeatureExtractor:
    """
    Combines rolling stats, FFT features, and lag features into a single
    flat feature vector for each window.

    Parameters
    ----------
    window_size : int
        Number of samples per window.
    fs : float
        Sampling frequency in Hz (used for FFT).
    n_fft_bands : int
        Number of frequency bands for spectral features.
    lags : list[int]
        Autocorrelation lags.
    """

    def __init__(
        self,
        window_size: int = 50,
        fs: float = 1.0,
        n_fft_bands: int = 4,
        lags: Optional[List[int]] = None,
    ) -> None:
        self.window_size = window_size
        self.fs = fs
        self.n_fft_bands = n_fft_bands
        self.lags = lags or [1, 2, 5, 10]

    @property
    def feature_dim(self) -> int:
        """Total number of features per window."""
        return 8 + (3 + self.n_fft_bands) + len(self.lags)

    def transform_window(self, window: np.ndarray) -> np.ndarray:
        """Extract features from a single window. Returns shape (feature_dim,)."""
        stats = rolling_stats(window)
        spectral = fft_features(window, fs=self.fs, n_bands=self.n_fft_bands)
        lags = lag_features(window, lags=self.lags)
        return np.concatenate([stats, spectral, lags]).astype(np.float32)

    def transform(
        self,
        values: np.ndarray,
        step: int = 1,
    ) -> np.ndarray:
        """
        Slide over a full time series and extract features for each window.

        Returns shape (n_windows, feature_dim).
        """
        n = len(values)
        indices = list(range(0, n - self.window_size + 1, step))
        if not indices:
            raise ValueError(
                f"Series length {n} is shorter than window_size {self.window_size}."
            )
        out = np.stack(
            [self.transform_window(values[i : i + self.window_size]) for i in indices]
        )
        return out

    def window_center_indices(self, n: int, step: int = 1) -> np.ndarray:
        """Return the index of the *last* sample for each window (used for alignment)."""
        starts = np.arange(0, n - self.window_size + 1, step)
        return starts + self.window_size - 1
