"""
Core unit tests for the time series anomaly detection system.
"""

import numpy as np
import pytest

from src.generator import build_default_dataset, TimeSeriesGenerator, GeneratorConfig, AnomalyConfig
from src.features import FeatureExtractor, rolling_stats, fft_features, lag_features
from src.models.isolation_forest import IsolationForestDetector
from src.detector import SlidingWindowDetector
from src.alerts import AlertManager, Severity, score_to_severity


# ---------------------------------------------------------------------------
# Generator tests
# ---------------------------------------------------------------------------

class TestGenerator:
    def test_default_dataset_shape(self):
        df, labels = build_default_dataset(n_samples=500)
        assert len(df) == 500
        assert len(labels) == 500
        assert "timestamp" in df.columns
        assert "value" in df.columns

    def test_anomalies_injected(self):
        df, labels = build_default_dataset(n_samples=500)
        assert labels.sum() > 0, "Expected at least one injected anomaly"

    def test_reproducibility(self):
        df1, labels1 = build_default_dataset(n_samples=200, random_seed=0)
        df2, labels2 = build_default_dataset(n_samples=200, random_seed=0)
        np.testing.assert_array_equal(df1["value"].values, df2["value"].values)
        np.testing.assert_array_equal(labels1, labels2)

    def test_different_seeds_differ(self):
        df1, _ = build_default_dataset(n_samples=200, random_seed=1)
        df2, _ = build_default_dataset(n_samples=200, random_seed=2)
        assert not np.allclose(df1["value"].values, df2["value"].values)

    def test_point_anomaly_injection(self):
        cfg = GeneratorConfig(
            n_samples=100,
            anomalies=[AnomalyConfig(anomaly_type="point", start_idx=50, magnitude=10.0)],
        )
        from src.generator import TimeSeriesGenerator
        gen = TimeSeriesGenerator(cfg)
        df, labels = gen.generate()
        assert labels[50] == True

    def test_collective_anomaly_injection(self):
        cfg = GeneratorConfig(
            n_samples=200,
            anomalies=[AnomalyConfig(
                anomaly_type="collective", start_idx=80, duration=10, magnitude=5.0
            )],
        )
        gen = TimeSeriesGenerator(cfg)
        _, labels = gen.generate()
        assert labels[80:90].all()


# ---------------------------------------------------------------------------
# Feature extractor tests
# ---------------------------------------------------------------------------

class TestFeatureExtractor:
    def test_rolling_stats_shape(self):
        window = np.random.randn(50)
        feats = rolling_stats(window)
        assert feats.shape == (8,)

    def test_fft_features_shape(self):
        window = np.random.randn(50)
        feats = fft_features(window, n_bands=4)
        assert feats.shape == (7,)  # 3 + 4 bands

    def test_lag_features_shape(self):
        window = np.random.randn(50)
        feats = lag_features(window, lags=[1, 2, 5, 10])
        assert feats.shape == (4,)

    def test_extractor_feature_dim(self):
        ext = FeatureExtractor(window_size=50, n_fft_bands=4, lags=[1, 2, 5, 10])
        # 8 (stats) + 7 (fft) + 4 (lags) = 19
        assert ext.feature_dim == 19

    def test_transform_shape(self):
        ext = FeatureExtractor(window_size=50)
        values = np.random.randn(200)
        features = ext.transform(values, step=10)
        # n_windows = (200 - 50) // 10 + 1 = 16
        assert features.shape == (16, ext.feature_dim)

    def test_transform_single_window(self):
        ext = FeatureExtractor(window_size=30)
        window = np.random.randn(30)
        feat = ext.transform_window(window)
        assert feat.shape == (ext.feature_dim,)

    def test_short_series_raises(self):
        ext = FeatureExtractor(window_size=100)
        values = np.random.randn(50)
        with pytest.raises(ValueError):
            ext.transform(values)


# ---------------------------------------------------------------------------
# Isolation Forest tests
# ---------------------------------------------------------------------------

class TestIsolationForestDetector:
    def test_fit_predict(self):
        X = np.random.randn(100, 10)
        det = IsolationForestDetector(contamination=0.1)
        labels = det.fit_predict(X)
        assert labels.shape == (100,)
        assert set(labels).issubset({0, 1})

    def test_score_samples(self):
        X = np.random.randn(100, 10)
        det = IsolationForestDetector(contamination=0.1)
        det.fit(X)
        scores = det.score_samples(X)
        assert scores.shape == (100,)

    def test_not_fitted_raises(self):
        det = IsolationForestDetector()
        with pytest.raises(RuntimeError):
            det.predict(np.random.randn(10, 5))

    def test_save_load(self, tmp_path):
        X = np.random.randn(100, 10)
        det = IsolationForestDetector(contamination=0.1)
        det.fit(X)
        path = tmp_path / "if.pkl"
        det.save(path)
        loaded = IsolationForestDetector.load(path)
        np.testing.assert_array_equal(det.predict(X), loaded.predict(X))


# ---------------------------------------------------------------------------
# Detector tests
# ---------------------------------------------------------------------------

class TestSlidingWindowDetector:
    def test_detect_returns_results(self):
        df, _ = build_default_dataset(n_samples=300)
        values = df["value"].to_numpy()

        ext = FeatureExtractor(window_size=30)
        feat = ext.transform(values, step=5)
        if_det = IsolationForestDetector(contamination=0.1)
        if_det.fit(feat)

        detector = SlidingWindowDetector(
            model=if_det, window_size=30, step=5, model_type="if"
        )
        results = detector.detect(values)
        expected_windows = len(range(0, len(values) - 30 + 1, 5))
        assert len(results) == expected_windows

    def test_sample_labels_length(self):
        df, _ = build_default_dataset(n_samples=200)
        values = df["value"].to_numpy()
        ext = FeatureExtractor(window_size=30)
        feat = ext.transform(values, step=5)
        if_det = IsolationForestDetector(contamination=0.1)
        if_det.fit(feat)
        detector = SlidingWindowDetector(
            model=if_det, window_size=30, step=5, model_type="if"
        )
        results = detector.detect(values)
        sample_labels = detector.to_sample_labels(results, len(values))
        assert len(sample_labels) == len(values)


# ---------------------------------------------------------------------------
# Alert manager tests
# ---------------------------------------------------------------------------

class TestAlertManager:
    def test_severity_mapping(self):
        assert score_to_severity(0.1) == Severity.LOW
        assert score_to_severity(0.5) == Severity.MEDIUM
        assert score_to_severity(0.9) == Severity.HIGH

    def test_alert_emitted(self):
        from src.detector import DetectionResult
        am = AlertManager(cooldown_seconds=0)
        result = DetectionResult(
            window_idx=0, sample_idx=50, timestamp=None,
            score=0.8, is_anomaly=True, latency_ms=0.1
        )
        alert = am.process(result)
        assert alert is not None
        assert alert.severity == Severity.HIGH

    def test_cooldown_suppresses(self):
        from src.detector import DetectionResult
        am = AlertManager(cooldown_seconds=3600)
        r = DetectionResult(
            window_idx=0, sample_idx=50, timestamp=None,
            score=0.9, is_anomaly=True, latency_ms=0.1
        )
        a1 = am.process(r)
        a2 = am.process(r)
        assert a1 is not None
        assert a2 is None  # suppressed by cooldown

    def test_non_anomaly_not_alerted(self):
        from src.detector import DetectionResult
        am = AlertManager(cooldown_seconds=0)
        r = DetectionResult(
            window_idx=0, sample_idx=50, timestamp=None,
            score=0.5, is_anomaly=False, latency_ms=0.1
        )
        alert = am.process(r)
        assert alert is None

    def test_acknowledge(self):
        from src.detector import DetectionResult
        am = AlertManager(cooldown_seconds=0)
        r = DetectionResult(
            window_idx=0, sample_idx=50, timestamp=None,
            score=0.9, is_anomaly=True, latency_ms=0.1
        )
        alert = am.process(r)
        assert am.acknowledge(alert.alert_id) is True
        alerts = am.get_alerts(acknowledged=True)
        assert any(a.alert_id == alert.alert_id for a in alerts)
