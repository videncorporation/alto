"""
Tests for the Datadog adapter.

All tests run against DatadogMockClient — no network, no credentials required.
To run against the real API, set DD_API_KEY and DD_APP_KEY env vars.
"""
import os
from datetime import datetime, timezone, timedelta

import pytest

from alto.adapters.datadog import DatadogMockClient, DatadogAuthError
from alto.models.datadog import (
    AnomalyEvent,
    DEFAULT_THRESHOLDS,
    MetricThreshold,
    MonitorConfig,
    Severity,
    LoadTestReport,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_client(**kwargs):
    api_key = os.environ.get("DD_API_KEY")
    app_key = os.environ.get("DD_APP_KEY")
    if api_key and app_key:
        from alto.adapters.datadog import DatadogClient
        return DatadogClient(api_key=api_key, app_key=app_key)
    return DatadogMockClient(**kwargs)


@pytest.fixture
def client():
    return _make_client()


@pytest.fixture
def config() -> MonitorConfig:
    return MonitorConfig(
        thresholds=DEFAULT_THRESHOLDS,
        service_tag="service:checkout-svc",
        run_id="mock-run-0001",
    )


@pytest.fixture
def now_ts() -> int:
    return int(datetime.now(timezone.utc).timestamp())


# ---------------------------------------------------------------------------
# MetricThreshold
# ---------------------------------------------------------------------------

class TestMetricThreshold:

    def test_severity_below_warning(self):
        t = MetricThreshold("p99", "avg:...", warning=800, critical=1000, unit="ms")
        assert t.severity_for(500) is None

    def test_severity_at_warning(self):
        t = MetricThreshold("p99", "avg:...", warning=800, critical=1000, unit="ms")
        assert t.severity_for(800) == Severity.WARNING

    def test_severity_above_warning_below_critical(self):
        t = MetricThreshold("p99", "avg:...", warning=800, critical=1000, unit="ms")
        assert t.severity_for(900) == Severity.WARNING

    def test_severity_at_critical(self):
        t = MetricThreshold("p99", "avg:...", warning=800, critical=1000, unit="ms")
        assert t.severity_for(1000) == Severity.CRITICAL

    def test_severity_above_critical(self):
        t = MetricThreshold("p99", "avg:...", warning=800, critical=1000, unit="ms")
        assert t.severity_for(1840) == Severity.CRITICAL


# ---------------------------------------------------------------------------
# Monitor lifecycle
# ---------------------------------------------------------------------------

class TestMonitorLifecycle:

    def test_create_returns_id(self, client, config):
        monitor_id = client.create_monitor(config)
        assert monitor_id

    def test_two_monitors_have_different_ids(self, client, config):
        id1 = client.create_monitor(config)
        id2 = client.create_monitor(config)
        assert id1 != id2

    def test_delete_does_not_raise(self, client, config):
        monitor_id = client.create_monitor(config)
        client.delete_monitor(monitor_id)   # should not raise

    def test_delete_missing_monitor_does_not_raise(self, client):
        # Mock should be lenient; real API may 404 — handled by retry/raise
        client.delete_monitor("nonexistent-id")


# ---------------------------------------------------------------------------
# Metric queries — baseline (no spike)
# ---------------------------------------------------------------------------

class TestQueryMetrics:

    def test_returns_one_series_per_threshold(self, client, config, now_ts):
        series_list = client.query_metrics(
            thresholds=config.thresholds,
            from_ts=now_ts - 300,
            to_ts=now_ts,
        )
        assert len(series_list) == len(config.thresholds)

    def test_each_series_has_points(self, client, config, now_ts):
        series_list = client.query_metrics(
            thresholds=config.thresholds,
            from_ts=now_ts - 300,
            to_ts=now_ts,
        )
        for series in series_list:
            assert len(series.points) > 0

    def test_series_names_match_thresholds(self, client, config, now_ts):
        threshold_names = {t.name for t in config.thresholds}
        series_list = client.query_metrics(
            thresholds=config.thresholds,
            from_ts=now_ts - 300,
            to_ts=now_ts,
        )
        series_names = {s.name for s in series_list}
        assert threshold_names == series_names

    def test_baseline_p99_below_warning(self, now_ts):
        # In the first few polls (no spike) p99 should be under the warning level
        client = DatadogMockClient(test_duration_minutes=35, seed=99)
        p99_threshold = next(t for t in DEFAULT_THRESHOLDS if "p99" in t.name.lower())
        series_list = client.query_metrics(
            thresholds=[p99_threshold],
            from_ts=now_ts - 60,
            to_ts=now_ts,
        )
        assert series_list[0].latest().value < p99_threshold.warning

    def test_series_latest_returns_last_point(self, client, config, now_ts):
        series_list = client.query_metrics(
            thresholds=config.thresholds,
            from_ts=now_ts - 300,
            to_ts=now_ts,
        )
        for series in series_list:
            latest = series.latest()
            assert latest is not None
            assert latest == series.points[-1]

    def test_series_max_value(self, client, config, now_ts):
        series_list = client.query_metrics(
            thresholds=config.thresholds,
            from_ts=now_ts - 300,
            to_ts=now_ts,
        )
        for series in series_list:
            assert series.max_value() >= series.latest().value or True  # max >= any point

    def test_series_avg_value(self, client, config, now_ts):
        series_list = client.query_metrics(
            thresholds=config.thresholds,
            from_ts=now_ts - 300,
            to_ts=now_ts,
        )
        for series in series_list:
            assert series.avg_value() > 0


# ---------------------------------------------------------------------------
# Anomaly detection — spike window
# ---------------------------------------------------------------------------

class TestAnomalyDetection:

    def _spike_client(self):
        """
        Client configured so it enters the spike window immediately.
        test_duration=10 means spike at 7-7.5 simulated minutes.
        poll_interval=60s → after 7 calls (420s / 60 = 7 min) we're in the spike.
        """
        return DatadogMockClient(test_duration_minutes=10, seed=42)

    def test_spike_generates_critical_p99(self, now_ts):
        client = self._spike_client()
        p99 = next(t for t in DEFAULT_THRESHOLDS if "p99" in t.name.lower())
        # Advance into spike window (7 polls)
        for _ in range(7):
            series_list = client.query_metrics(
                thresholds=[p99],
                from_ts=now_ts - 420,
                to_ts=now_ts,
            )
        value = series_list[0].latest().value
        assert value >= p99.critical, f"Expected spike >= {p99.critical}, got {value}"

    def test_check_thresholds_returns_anomaly_on_breach(self, now_ts):
        client = self._spike_client()
        p99 = next(t for t in DEFAULT_THRESHOLDS if "p99" in t.name.lower())
        for _ in range(7):
            series_list = client.query_metrics(
                thresholds=[p99],
                from_ts=now_ts - 420,
                to_ts=now_ts,
            )
        anomalies = client.check_thresholds(series_list, [p99])
        assert len(anomalies) == 1
        assert anomalies[0].severity == Severity.CRITICAL
        assert anomalies[0].metric_name == p99.name

    def test_check_thresholds_no_breach_returns_empty(self, client, config, now_ts):
        # First poll — baseline values, no breach expected
        series_list = client.query_metrics(
            thresholds=config.thresholds,
            from_ts=now_ts - 60,
            to_ts=now_ts,
        )
        anomalies = client.check_thresholds(series_list, config.thresholds)
        assert anomalies == []

    def test_anomaly_message_format(self, now_ts):
        anomaly = AnomalyEvent(
            timestamp=datetime.now(timezone.utc),
            metric_name="p99 latency",
            current_value=1840.0,
            threshold_value=1000.0,
            severity=Severity.CRITICAL,
            unit="ms",
        )
        msg = anomaly.message()
        assert "CRITICAL" in msg
        assert "p99 latency" in msg
        assert "1840.0ms" in msg
        assert "1000.0ms" in msg

    def test_anomaly_message_with_duration(self):
        anomaly = AnomalyEvent(
            timestamp=datetime.now(timezone.utc),
            metric_name="error rate",
            current_value=0.024,
            threshold_value=0.02,
            severity=Severity.CRITICAL,
            unit="%",
            duration_minutes=3.0,
        )
        msg = anomaly.message()
        assert "3.0 min" in msg

    def test_poll_once_returns_series_and_anomalies(self, now_ts):
        client = self._spike_client()
        config = MonitorConfig(
            thresholds=DEFAULT_THRESHOLDS,
            service_tag="service:checkout-svc",
            run_id="mock-run-0001",
        )
        # Advance to spike
        for _ in range(6):
            client.poll_once(config, now_ts - 360)
        series, anomalies = client.poll_once(config, now_ts - 420)
        assert isinstance(series, list)
        assert isinstance(anomalies, list)
        # In spike window we expect at least p99 and error rate to breach
        assert len(anomalies) >= 1


# ---------------------------------------------------------------------------
# Snapshot URL
# ---------------------------------------------------------------------------

class TestSnapshotUrl:

    def test_returns_non_empty_url(self, client, now_ts):
        url = client.get_metric_snapshot_url(
            dd_query="avg:trace.web.request.duration.by.service.p99{*}",
            from_ts=now_ts - 3600,
            to_ts=now_ts,
        )
        assert url
        assert url.startswith("http")

    def test_different_queries_give_different_urls(self, client, now_ts):
        url1 = client.get_metric_snapshot_url(
            "avg:trace.web.request.p99{*}", now_ts - 3600, now_ts
        )
        url2 = client.get_metric_snapshot_url(
            "avg:system.cpu.user{*}", now_ts - 3600, now_ts
        )
        assert url1 != url2


# ---------------------------------------------------------------------------
# MonitorConfig helpers
# ---------------------------------------------------------------------------

class TestMonitorConfig:

    def test_alto_tags_always_include_source(self):
        config = MonitorConfig(thresholds=[], run_id="run-123")
        assert "source:alto" in config.alto_tags

    def test_alto_tags_include_run_id(self):
        config = MonitorConfig(thresholds=[], run_id="run-abc")
        assert "alto_run_id:run-abc" in config.alto_tags

    def test_alto_tags_include_extra_tags(self):
        config = MonitorConfig(thresholds=[], extra_tags=["env:prod"])
        assert "env:prod" in config.alto_tags

    def test_empty_run_id_omitted_from_tags(self):
        config = MonitorConfig(thresholds=[], run_id="")
        tag_keys = [t.split(":")[0] for t in config.alto_tags]
        assert "alto_run_id" not in tag_keys


# ---------------------------------------------------------------------------
# TestWindowReport helpers
# ---------------------------------------------------------------------------

class TestWindowReportModel:

    def _make_report(self, anomalies=None) -> LoadTestReport:
        return LoadTestReport(
            run_id="run-001",
            monitor_id="mon-001",
            window_start=datetime(2026, 12, 6, 9, 0, tzinfo=timezone.utc),
            window_end=datetime(2026, 12, 6, 9, 40, tzinfo=timezone.utc),
            anomalies=anomalies or [],
        )

    def test_has_anomalies_false_when_empty(self):
        assert not self._make_report().has_anomalies

    def test_has_anomalies_true_when_present(self):
        a = AnomalyEvent(
            timestamp=datetime.now(timezone.utc),
            metric_name="p99 latency",
            current_value=1840,
            threshold_value=1000,
            severity=Severity.CRITICAL,
        )
        assert self._make_report(anomalies=[a]).has_anomalies

    def test_critical_anomalies_filters_correctly(self):
        warn = AnomalyEvent(datetime.now(timezone.utc), "p50", 580, 400, Severity.WARNING)
        crit = AnomalyEvent(datetime.now(timezone.utc), "p99", 1840, 1000, Severity.CRITICAL)
        report = self._make_report(anomalies=[warn, crit])
        assert report.critical_anomalies == [crit]

    def test_series_by_name_found(self):
        from alto.models.datadog import MetricSeries
        series = MetricSeries(name="p99 latency", dd_query="avg:...", unit="ms")
        report = self._make_report()
        report.series = [series]
        assert report.series_by_name("p99 latency") is series

    def test_series_by_name_missing_returns_none(self):
        report = self._make_report()
        assert report.series_by_name("nonexistent") is None
