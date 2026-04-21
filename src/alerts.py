"""
Alert manager with severity levels, cooldown periods, and deduplication.

Alert lifecycle
---------------
1. A DetectionResult with is_anomaly=True is submitted to AlertManager.
2. The manager assigns a severity level based on the anomaly score.
3. Deduplication: if an alert for the same region was recently emitted
   (within cooldown_seconds), the new alert is suppressed.
4. Confirmed alerts are stored in an in-memory ring buffer and can be
   retrieved via get_alerts().
5. Subscribers can register callbacks (e.g. SSE push, webhook) that are
   invoked synchronously on each new alert.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Deque, Dict, List, Optional

from .detector import DetectionResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Severity levels
# ---------------------------------------------------------------------------

class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


def score_to_severity(score: float, low: float = 0.3, high: float = 0.7) -> Severity:
    """
    Map a normalised anomaly score [0, 1] to a severity level.

    Parameters
    ----------
    score : float  [0, 1]
    low   : float  threshold below which severity is LOW
    high  : float  threshold above which severity is HIGH
    """
    if score >= high:
        return Severity.HIGH
    if score >= low:
        return Severity.MEDIUM
    return Severity.LOW


# ---------------------------------------------------------------------------
# Alert data class
# ---------------------------------------------------------------------------

@dataclass
class Alert:
    """A confirmed anomaly alert."""

    alert_id: int
    detection: DetectionResult
    severity: Severity
    created_at: float = field(default_factory=time.time)  # Unix timestamp
    acknowledged: bool = False

    def to_dict(self) -> Dict:
        return {
            "alert_id": self.alert_id,
            "window_idx": self.detection.window_idx,
            "sample_idx": self.detection.sample_idx,
            "timestamp": (
                self.detection.timestamp.isoformat()
                if self.detection.timestamp is not None
                else None
            ),
            "score": round(self.detection.score, 6),
            "severity": self.severity.value,
            "latency_ms": round(self.detection.latency_ms, 3),
            "created_at": self.created_at,
            "acknowledged": self.acknowledged,
        }


# ---------------------------------------------------------------------------
# Alert manager
# ---------------------------------------------------------------------------

class AlertManager:
    """
    Thread-safe alert manager.

    Parameters
    ----------
    cooldown_seconds : float
        Minimum time between alerts for the same region (deduplication window).
    max_alerts : int
        Maximum number of alerts to keep in the ring buffer.
    low_threshold : float
        Score threshold for LOW severity.
    high_threshold : float
        Score threshold for HIGH severity.
    score_normaliser : callable | None
        Optional function (score) -> float[0,1] to normalise raw scores.
    """

    def __init__(
        self,
        cooldown_seconds: float = 60.0,
        max_alerts: int = 1000,
        low_threshold: float = 0.3,
        high_threshold: float = 0.7,
        score_normaliser: Optional[Callable[[float], float]] = None,
    ) -> None:
        self.cooldown_seconds = cooldown_seconds
        self.max_alerts = max_alerts
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.score_normaliser = score_normaliser

        self._alerts: Deque[Alert] = deque(maxlen=max_alerts)
        self._last_alert_time: float = 0.0
        self._counter: int = 0
        self._lock = threading.Lock()
        self._subscribers: List[Callable[[Alert], None]] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, result: DetectionResult) -> Optional[Alert]:
        """
        Process a DetectionResult.  Returns an Alert if one was emitted,
        or None if the result was suppressed (not anomalous or in cooldown).
        """
        if not result.is_anomaly:
            return None

        with self._lock:
            now = time.time()

            # Cooldown check
            if now - self._last_alert_time < self.cooldown_seconds:
                logger.debug(
                    "Alert suppressed (cooldown): sample_idx=%d", result.sample_idx
                )
                return None

            # Normalise score
            score = result.score
            if self.score_normaliser is not None:
                score = self.score_normaliser(score)
            # Clamp to [0, 1]
            score = max(0.0, min(1.0, score))

            severity = score_to_severity(score, self.low_threshold, self.high_threshold)
            self._counter += 1
            alert = Alert(
                alert_id=self._counter,
                detection=result,
                severity=severity,
                created_at=now,
            )
            self._alerts.append(alert)
            self._last_alert_time = now

        logger.info(
            "Alert #%d emitted: severity=%s score=%.4f sample_idx=%d",
            alert.alert_id,
            alert.severity.value,
            score,
            result.sample_idx,
        )

        # Notify subscribers outside the lock
        for cb in self._subscribers:
            try:
                cb(alert)
            except Exception as exc:
                logger.error("Subscriber callback raised: %s", exc)

        return alert

    def process_batch(self, results: List[DetectionResult]) -> List[Alert]:
        """Process a list of DetectionResults and return emitted alerts."""
        alerts = []
        for r in results:
            alert = self.process(r)
            if alert is not None:
                alerts.append(alert)
        return alerts

    def get_alerts(
        self,
        severity: Optional[Severity] = None,
        limit: int = 100,
        acknowledged: Optional[bool] = None,
    ) -> List[Alert]:
        """
        Retrieve stored alerts with optional filtering.

        Parameters
        ----------
        severity     : filter by severity level
        limit        : maximum number of alerts to return (most recent first)
        acknowledged : filter by acknowledgement status
        """
        with self._lock:
            alerts = list(self._alerts)

        # Apply filters
        if severity is not None:
            alerts = [a for a in alerts if a.severity == severity]
        if acknowledged is not None:
            alerts = [a for a in alerts if a.acknowledged == acknowledged]

        # Most recent first
        alerts = sorted(alerts, key=lambda a: a.created_at, reverse=True)
        return alerts[:limit]

    def acknowledge(self, alert_id: int) -> bool:
        """Mark an alert as acknowledged. Returns True if found."""
        with self._lock:
            for alert in self._alerts:
                if alert.alert_id == alert_id:
                    alert.acknowledged = True
                    return True
        return False

    def subscribe(self, callback: Callable[[Alert], None]) -> None:
        """Register a callback to be invoked on each new alert."""
        self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[Alert], None]) -> None:
        """Remove a previously registered callback."""
        self._subscribers = [cb for cb in self._subscribers if cb is not callback]

    def clear(self) -> None:
        """Clear all stored alerts (useful for testing)."""
        with self._lock:
            self._alerts.clear()
            self._last_alert_time = 0.0

    @property
    def total_alerts(self) -> int:
        return self._counter

    def summary(self) -> Dict:
        """Return a summary dict of current alert counts by severity."""
        with self._lock:
            alerts = list(self._alerts)
        return {
            "total": len(alerts),
            "high": sum(1 for a in alerts if a.severity == Severity.HIGH),
            "medium": sum(1 for a in alerts if a.severity == Severity.MEDIUM),
            "low": sum(1 for a in alerts if a.severity == Severity.LOW),
            "unacknowledged": sum(1 for a in alerts if not a.acknowledged),
        }
