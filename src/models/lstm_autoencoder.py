"""
LSTM Autoencoder for time series anomaly detection.

Architecture
------------
Encoder: stacked LSTM → latent representation
Decoder: stacked LSTM → reconstructed sequence

Anomaly score = mean squared reconstruction error over the window.
A sample is flagged as anomalous when its reconstruction error exceeds
a threshold determined during training (mean + k * std of training errors).
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Neural network definition
# ---------------------------------------------------------------------------

class LSTMAutoencoder(nn.Module):
    """
    Sequence-to-sequence LSTM autoencoder.

    Parameters
    ----------
    input_size : int
        Number of features per time step (1 for univariate).
    hidden_size : int
        Number of LSTM hidden units.
    num_layers : int
        Number of stacked LSTM layers in encoder and decoder.
    dropout : float
        Dropout probability between LSTM layers (only applied when num_layers > 1).
    """

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.decoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.output_layer = nn.Linear(hidden_size, input_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor of shape (batch, seq_len, input_size)

        Returns
        -------
        reconstruction : Tensor of shape (batch, seq_len, input_size)
        """
        batch_size, seq_len, _ = x.shape

        # Encode
        _, (hidden, cell) = self.encoder(x)

        # Repeat the latent vector across the sequence length for the decoder
        latent = hidden[-1].unsqueeze(1).repeat(1, seq_len, 1)  # (B, T, H)

        # Decode
        decoder_out, _ = self.decoder(latent)
        reconstruction = self.output_layer(decoder_out)
        return reconstruction


# ---------------------------------------------------------------------------
# High-level detector wrapper
# ---------------------------------------------------------------------------

class LSTMAutoencoderDetector:
    """
    Wraps LSTMAutoencoder with training, scoring, and persistence logic.

    Parameters
    ----------
    window_size : int
        Number of time steps per window (sequence length).
    hidden_size : int
        LSTM hidden units.
    num_layers : int
        Stacked LSTM layers.
    dropout : float
        Dropout rate.
    lr : float
        Learning rate for Adam optimiser.
    epochs : int
        Training epochs.
    batch_size : int
        Mini-batch size.
    threshold_sigma : float
        Number of standard deviations above mean training error to set threshold.
    device : torch.device | None
        Compute device; auto-detected if None.
    """

    def __init__(
        self,
        window_size: int = 50,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        lr: float = 1e-3,
        epochs: int = 30,
        batch_size: int = 64,
        threshold_sigma: float = 2.0,
        device: Optional[torch.device] = None,
    ) -> None:
        self.window_size = window_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.threshold_sigma = threshold_sigma
        self.device = device or DEVICE

        self._model: Optional[LSTMAutoencoder] = None
        self._threshold: float = 0.0
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def fit(self, windows: np.ndarray) -> "LSTMAutoencoderDetector":
        """
        Train the autoencoder on a set of windows.

        Parameters
        ----------
        windows : np.ndarray of shape (n_windows, window_size)
            Raw (normalised) time series windows.
        """
        # Normalise per-window
        windows = self._normalise(windows)

        # Build model
        self._model = LSTMAutoencoder(
            input_size=1,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self.device)

        # Prepare data
        X = torch.tensor(windows[:, :, None], dtype=torch.float32)
        dataset = TensorDataset(X)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optimiser = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        self._model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for (batch,) in loader:
                batch = batch.to(self.device)
                optimiser.zero_grad()
                recon = self._model(batch)
                loss = criterion(recon, batch)
                loss.backward()
                nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                optimiser.step()
                epoch_loss += loss.item() * len(batch)
            avg = epoch_loss / len(windows)
            if (epoch + 1) % 10 == 0 or epoch == 0:
                logger.info("Epoch %d/%d  loss=%.6f", epoch + 1, self.epochs, avg)

        # Compute threshold on training data using percentile
        # threshold_sigma is repurposed as the percentile (e.g., 2.0 → 95th)
        errors = self._reconstruction_errors(windows)
        percentile = min(99.0, 90.0 + self.threshold_sigma * 2.5)
        self._threshold = float(np.percentile(errors, percentile))
        self._is_fitted = True
        logger.info(
            "LSTMAutoencoderDetector fitted. Threshold=%.6f", self._threshold
        )
        return self

    def predict(self, windows: np.ndarray) -> np.ndarray:
        """
        Predict anomaly labels (1 = anomaly).

        Parameters
        ----------
        windows : np.ndarray of shape (n_windows, window_size)
        """
        scores = self.score_samples(windows)
        return (scores > self._threshold).astype(int)

    def score_samples(self, windows: np.ndarray) -> np.ndarray:
        """
        Return per-window reconstruction error (higher = more anomalous).
        """
        self._check_fitted()
        windows = self._normalise(windows)
        return self._reconstruction_errors(windows)

    def fit_predict(self, windows: np.ndarray) -> np.ndarray:
        return self.fit(windows).predict(windows)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": self._model.state_dict(),
                "config": {
                    "window_size": self.window_size,
                    "hidden_size": self.hidden_size,
                    "num_layers": self.num_layers,
                    "dropout": self.dropout,
                },
                "threshold": self._threshold,
            },
            path,
        )
        logger.info("LSTMAutoencoderDetector saved to %s", path)

    @classmethod
    def load(cls, path: str | Path, device: Optional[torch.device] = None) -> "LSTMAutoencoderDetector":
        device = device or DEVICE
        data = torch.load(path, map_location=device)
        cfg = data["config"]
        obj = cls(
            window_size=cfg["window_size"],
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["num_layers"],
            dropout=cfg["dropout"],
            device=device,
        )
        obj._model = LSTMAutoencoder(
            input_size=1,
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["num_layers"],
            dropout=cfg["dropout"],
        ).to(device)
        obj._model.load_state_dict(data["model_state"])
        obj._threshold = data["threshold"]
        obj._is_fitted = True
        logger.info("LSTMAutoencoderDetector loaded from %s", path)
        return obj

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise(windows: np.ndarray) -> np.ndarray:
        """Z-score normalise each window independently."""
        mu = windows.mean(axis=1, keepdims=True)
        sigma = windows.std(axis=1, keepdims=True) + 1e-8
        return (windows - mu) / sigma

    def _reconstruction_errors(self, windows: np.ndarray) -> np.ndarray:
        """Compute per-window MSE reconstruction error."""
        self._model.eval()
        errors = []
        X = torch.tensor(windows[:, :, None], dtype=torch.float32)
        dataset = TensorDataset(X)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        with torch.no_grad():
            for (batch,) in loader:
                batch = batch.to(self.device)
                recon = self._model(batch)
                mse = ((recon - batch) ** 2).mean(dim=(1, 2))
                errors.append(mse.cpu().numpy())
        return np.concatenate(errors)

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("Detector has not been fitted. Call fit() first.")

    def __repr__(self) -> str:
        return (
            f"LSTMAutoencoderDetector("
            f"window_size={self.window_size}, "
            f"hidden_size={self.hidden_size}, "
            f"epochs={self.epochs})"
        )
