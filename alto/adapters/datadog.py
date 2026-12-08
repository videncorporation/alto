"""
Datadog adapter for ALTO.

Two implementations behind one interface:
  - DatadogClient     : real Datadog REST API (v1 + v2)
  - DatadogMockClient : deterministic fake for local development and CI

The mock generates metric data whose spike pattern matches CloudTestMockClient
so the full orchestrator loop can be exercised without any external services.

Datadog API docs:
  Metrics timeseries : https://docs.datadoghq.com/api/latest/metrics/#query-timeseries-data
  Monitors           : https://docs.datadoghq.com/api/latest/monitors/
  Graph snapshots    : https://docs.datadoghq.com/api/latest/snapshots/
"""
from __future__ import annotations

import logging
import math
import random
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone, timedelta
from typing import Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from alto.models.datadog import (
    AnomalyEvent,
    MetricPoint,
    MetricSeries,
    MetricThreshold,
    MonitorConfig,
    Severity,
    LoadTestReport,
)

log = logging.getLogger(__name__)

# Datadog base URLs — swap to datadoghq.eu for EU tenants
_DD_API_V1 = "https://api.datadoghq.com/api/v1"
_DD_API_V2 = "https://api.datadoghq.com/api/v2"

# Interval at which ALTO polls metrics during a test (seconds)
DEFAULT_POLL_INTERVAL = 60


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class DatadogError(Exception):
    """Base class for all Datadog adapter errors."""

class DatadogAuthError(DatadogError):
    """Raised on 403 — invalid or missing API / app key."""

class DatadogRateLimitError(DatadogError):
    """Raised when Datadog returns 429."""


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class BaseDatadogClient(ABC):

    @abstractmethod
    def create_monitor(self, config: MonitorConfig) -> str:
        """
        Create a Datadog monitor scoped to the load test run.
        Returns the monitor_id string.
        """

    @abstractmethod
    def delete_monitor(self, monitor_id: str) -> None:
        """Delete the monitor created for this run."""

    @abstractmethod
    def query_metrics(
        self,
        thresholds: list[MetricThreshold],
        from_ts: int,
        to_ts: int,
        service_tag: str = "*",
    ) -> list[MetricSeries]:
        """
        Query Datadog for all metric series in the given epoch-second window.
        Returns one MetricSeries per threshold.
        """

    @abstractmethod
    def get_metric_snapshot_url(
        self,
        dd_query: str,
        from_ts: int,
        to_ts: int,
    ) -> str:
        """
        Request a Datadog graph snapshot PNG for a metric over the window.
        Returns the snapshot URL (hosted by Datadog, valid ~24 h).
        """

    # ------------------------------------------------------------------
    # Shared logic
    # ------------------------------------------------------------------

    def check_thresholds(
        self,
        series_list: list[MetricSeries],
        thresholds: list[MetricThreshold],
        at: Optional[datetime] = None,
    ) -> list[AnomalyEvent]:
        """
        Compare the latest value in each series against its threshold.
        Returns AnomalyEvent objects for every breach found.
        """
        at = at or datetime.now(timezone.utc)
        threshold_map = {t.name: t for t in thresholds}
        anomalies: list[AnomalyEvent] = []

        for series in series_list:
            threshold = threshold_map.get(series.name)
            if threshold is None:
                continue
            latest = series.latest()
            if latest is None:
                continue
            severity = threshold.severity_for(latest.value)
            if severity is not None:
                anomalies.append(AnomalyEvent(
                    timestamp=at,
                    metric_name=series.name,
                    current_value=latest.value,
                    threshold_value=(
                        threshold.critical
                        if severity == Severity.CRITICAL
                        else threshold.warning
                    ),
                    severity=severity,
                    unit=threshold.unit,
                    dd_query=threshold.dd_query,
                ))

        return anomalies

    def poll_once(
        self,
        config: MonitorConfig,
        window_start_ts: int,
    ) -> tuple[list[MetricSeries], list[AnomalyEvent]]:
        """
        Single poll: query metrics from window_start to now, run threshold
        checks, return (series, anomalies).
        """
        now_ts = int(datetime.now(timezone.utc).timestamp())
        series = self.query_metrics(
            thresholds=config.thresholds,
            from_ts=window_start_ts,
            to_ts=now_ts,
            service_tag=config.service_tag,
        )
        anomalies = self.check_thresholds(series, config.thresholds)
        return series, anomalies


# ---------------------------------------------------------------------------
# Real Datadog client
# ---------------------------------------------------------------------------

def _build_session(retries: int = 3) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=retries,
        backoff_factor=1.5,
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=["GET", "POST", "DELETE"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    return session


class DatadogClient(BaseDatadogClient):
    """
    Real Datadog REST client.

    Args:
        api_key : DD-API-KEY from your Datadog org settings.
        app_key : DD-APPLICATION-KEY (read-only scope: metrics, monitors, snapshots).
        site    : Datadog site — "datadoghq.com" (default) or "datadoghq.eu".
        timeout : HTTP timeout in seconds.
    """

    def __init__(
        self,
        api_key: str,
        app_key: str,
        site: str = "datadoghq.com",
        timeout: int = 30,
    ) -> None:
        self._timeout = timeout
        self._session = _build_session()
        self._session.headers.update({
            "DD-API-KEY": api_key,
            "DD-APPLICATION-KEY": app_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        })
        self._v1 = f"https://api.{site}/api/v1"
        self._v2 = f"https://api.{site}/api/v2"

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    def _get(self, url: str, params: Optional[dict] = None) -> dict:
        resp = self._session.get(url, params=params, timeout=self._timeout)
        self._raise(resp)
        return resp.json()

    def _post(self, url: str, body: dict) -> dict:
        resp = self._session.post(url, json=body, timeout=self._timeout)
        self._raise(resp)
        return resp.json()

    def _delete(self, url: str) -> None:
        resp = self._session.delete(url, timeout=self._timeout)
        self._raise(resp)

    @staticmethod
    def _raise(resp: requests.Response) -> None:
        if resp.status_code == 403:
            raise DatadogAuthError(
                "Datadog returned 403. Check DD-API-KEY and DD-APPLICATION-KEY."
            )
        if resp.status_code == 429:
            raise DatadogRateLimitError(
                f"Datadog rate limit hit. Retry-After: "
                f"{resp.headers.get('X-RateLimit-Reset', 'unknown')}"
            )
        resp.raise_for_status()

    # ------------------------------------------------------------------
    # Interface implementation
    # ------------------------------------------------------------------

    def create_monitor(self, config: MonitorConfig) -> str:
        # Create one composite monitor that alerts on any threshold breach.
        # Uses the first critical threshold as the query; additional thresholds
        # can be added as separate monitors or handled via the polling loop.
        first = config.thresholds[0]
        scoped_query = first.dd_query.replace("{*}", f"{{{config.service_tag}}}")
        body = {
            "type": "metric alert",
            "name": f"ALTO load test — {first.name} [{config.run_id}]",
            "query": (
                f"avg(last_2m):{scoped_query} > {first.critical}"
            ),
            "message": (
                f"ALTO anomaly during load test run {config.run_id}. "
                "Check Teams #load-test-orchestrator for details."
            ),
            "tags": config.alto_tags,
            "options": {
                "notify_no_data": False,
                "evaluation_delay": 0,
                "thresholds": {
                    "critical": first.critical,
                    "warning": first.warning,
                },
            },
        }
        data = self._post(f"{self._v1}/monitor", body)
        monitor_id = str(data["id"])
        log.info("Created Datadog monitor %s for run %s", monitor_id, config.run_id)
        return monitor_id

    def delete_monitor(self, monitor_id: str) -> None:
        self._delete(f"{self._v1}/monitor/{monitor_id}")
        log.info("Deleted Datadog monitor %s", monitor_id)

    def query_metrics(
        self,
        thresholds: list[MetricThreshold],
        from_ts: int,
        to_ts: int,
        service_tag: str = "*",
    ) -> list[MetricSeries]:
        series_list: list[MetricSeries] = []

        for threshold in thresholds:
            scoped = threshold.dd_query.replace("{*}", f"{{{service_tag}}}")
            try:
                data = self._get(
                    f"{self._v1}/query",
                    params={"from": from_ts, "to": to_ts, "query": scoped},
                )
                points = self._parse_points(data)
            except Exception as exc:
                log.warning("Metric query failed for '%s': %s", threshold.name, exc)
                points = []

            series_list.append(MetricSeries(
                name=threshold.name,
                dd_query=scoped,
                points=points,
                unit=threshold.unit,
            ))

        return series_list

    @staticmethod
    def _parse_points(data: dict) -> list[MetricPoint]:
        """Parse Datadog v1 query response into MetricPoint list."""
        points: list[MetricPoint] = []
        for series in data.get("series", []):
            for ts_ms, val in series.get("pointlist", []):
                if val is None:
                    continue
                points.append(MetricPoint(
                    timestamp=datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc),
                    value=float(val),
                ))
        return points

    def get_metric_snapshot_url(
        self,
        dd_query: str,
        from_ts: int,
        to_ts: int,
    ) -> str:
        data = self._get(
            f"{self._v1}/graph/snapshot",
            params={
                "metric_query": dd_query,
                "start": from_ts,
                "end": to_ts,
            },
        )
        url = data.get("snapshot_url", "")
        log.info("Snapshot URL: %s", url)
        return url


# ---------------------------------------------------------------------------
# Mock Datadog client
# ---------------------------------------------------------------------------

class DatadogMockClient(BaseDatadogClient):
    """
    Deterministic Datadog fake — no network calls.

    Metric generation is synchronized with CloudTestMockClient's spike pattern:
    p99 latency and error rate spike at ~70% of the hold phase, so the full
    ALTO orchestrator loop (detect → alert → Jira → Confluence) can be driven
    end-to-end in tests with no external services.

    Args:
        test_duration_minutes : simulated hold duration used to place the spike
        seed                  : random seed for reproducibility
    """

    def __init__(
        self,
        test_duration_minutes: int = 35,
        seed: int = 42,
    ) -> None:
        random.seed(seed)
        self._test_duration = test_duration_minutes
        self._monitors: dict[str, MonitorConfig] = {}
        self._monitor_counter = 0
        self._call_count = 0   # advances simulated time on each query_metrics call

    # ------------------------------------------------------------------
    # Interface implementation
    # ------------------------------------------------------------------

    def create_monitor(self, config: MonitorConfig) -> str:
        self._monitor_counter += 1
        monitor_id = f"mock-monitor-{self._monitor_counter:04d}"
        self._monitors[monitor_id] = config
        log.info("[MOCK] Created monitor %s for run %s", monitor_id, config.run_id)
        return monitor_id

    def delete_monitor(self, monitor_id: str) -> None:
        self._monitors.pop(monitor_id, None)
        log.info("[MOCK] Deleted monitor %s", monitor_id)

    def query_metrics(
        self,
        thresholds: list[MetricThreshold],
        from_ts: int,
        to_ts: int,
        service_tag: str = "*",
    ) -> list[MetricSeries]:
        self._call_count += 1
        now = datetime.now(timezone.utc)

        # Simulated elapsed minutes drives the spike window
        elapsed = self._call_count * (DEFAULT_POLL_INTERVAL / 60)
        in_spike = (
            self._test_duration * 0.65
            < elapsed
            < self._test_duration * 0.75
        )

        series_list: list[MetricSeries] = []

        for threshold in thresholds:
            value = self._generate_value(threshold, in_spike)
            series_list.append(MetricSeries(
                name=threshold.name,
                dd_query=threshold.dd_query,
                points=[MetricPoint(timestamp=now, value=value)],
                unit=threshold.unit,
            ))

        return series_list

    def get_metric_snapshot_url(
        self,
        dd_query: str,
        from_ts: int,
        to_ts: int,
    ) -> str:
        # Return a stable fake URL — the Jira adapter needs something to attach
        return (
            f"https://mock.datadoghq.com/graph/snapshot"
            f"?query={dd_query[:40].replace(' ', '+')}"
            f"&start={from_ts}&end={to_ts}"
        )

    # ------------------------------------------------------------------
    # Value generation
    # ------------------------------------------------------------------

    @staticmethod
    def _generate_value(threshold: MetricThreshold, in_spike: bool) -> float:
        name = threshold.name.lower()

        if "p99" in name:
            baseline = random.uniform(300, 450)
            return 1840.0 if in_spike else baseline

        if "p50" in name:
            baseline = random.uniform(130, 160)
            return 580.0 if in_spike else baseline

        if "error" in name:
            baseline = random.uniform(0.001, 0.003)
            return 0.024 if in_spike else baseline

        if "cpu" in name:
            baseline = random.uniform(45, 60)
            return 88.0 if in_spike else baseline

        if "db" in name or "pool" in name or "connection" in name:
            baseline = random.uniform(40, 55)
            return 92.0 if in_spike else baseline

        # Generic metric: oscillate around 50% of the warning threshold
        baseline = threshold.warning * 0.5
        return baseline + random.uniform(-baseline * 0.1, baseline * 0.1)
