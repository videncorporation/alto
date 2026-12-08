"""
Datadog domain objects used by ALTO.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


class Severity(str, Enum):
    WARNING  = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass
class MetricThreshold:
    """
    One metric ALTO watches during a load test, with its alert levels.

    name         : human label shown in Teams / Jira  ("p99 latency")
    dd_query     : Datadog metric query string
                   e.g. "avg:trace.web.request.duration.by.service.p99{*}"
    warning      : value that triggers a WARNING alert
    critical     : value that triggers a CRITICAL alert
    unit         : display unit for messages ("ms", "%", "connections")
    """
    name: str
    dd_query: str
    warning: float
    critical: float
    unit: str = ""

    def severity_for(self, value: float) -> Optional[Severity]:
        if value >= self.critical:
            return Severity.CRITICAL
        if value >= self.warning:
            return Severity.WARNING
        return None


# Default thresholds used when the SRE team has not yet calibrated their own.
# These are conservative starting values — tune in Week 1 calibration session.
DEFAULT_THRESHOLDS: list[MetricThreshold] = [
    MetricThreshold(
        name="p99 latency",
        dd_query="avg:trace.web.request.duration.by.service.p99{*}",
        warning=800.0,
        critical=1000.0,
        unit="ms",
    ),
    MetricThreshold(
        name="p50 latency",
        dd_query="avg:trace.web.request.duration.by.service.p50{*}",
        warning=400.0,
        critical=600.0,
        unit="ms",
    ),
    MetricThreshold(
        name="error rate",
        dd_query="sum:trace.web.request.errors{*}.as_rate() / sum:trace.web.request.hits{*}.as_rate()",
        warning=0.01,
        critical=0.02,
        unit="%",
    ),
    MetricThreshold(
        name="CPU utilization",
        dd_query="avg:system.cpu.user{*}",
        warning=70.0,
        critical=85.0,
        unit="%",
    ),
    MetricThreshold(
        name="DB connection pool",
        dd_query="avg:checkout_svc.db.pool.utilization{*}",
        warning=70.0,
        critical=90.0,
        unit="%",
    ),
]


@dataclass
class MonitorConfig:
    """
    Configuration for the scoped Datadog monitor ALTO creates at test start
    and deletes at test end.

    thresholds  : which metrics to watch and at what levels
    service_tag : Datadog tag scope, e.g. "service:checkout-svc"
    run_id      : CloudTest run ID, embedded in monitor tags for traceability
    """
    thresholds: list[MetricThreshold]
    service_tag: str = "*"
    run_id: str = ""
    extra_tags: list[str] = field(default_factory=list)

    @property
    def alto_tags(self) -> list[str]:
        tags = ["team:resiliency", "source:alto"]
        if self.run_id:
            tags.append(f"alto_run_id:{self.run_id}")
        tags.extend(self.extra_tags)
        return tags


@dataclass
class MetricPoint:
    """Single (timestamp, value) pair from a Datadog timeseries query."""
    timestamp: datetime
    value: float


@dataclass
class MetricSeries:
    """Named time series returned by a single Datadog metric query."""
    name: str           # matches MetricThreshold.name
    dd_query: str
    points: list[MetricPoint] = field(default_factory=list)
    unit: str = ""

    def latest(self) -> Optional[MetricPoint]:
        return self.points[-1] if self.points else None

    def max_value(self) -> float:
        return max((p.value for p in self.points), default=0.0)

    def avg_value(self) -> float:
        if not self.points:
            return 0.0
        return sum(p.value for p in self.points) / len(self.points)


@dataclass
class AnomalyEvent:
    """
    A threshold breach detected during a load test.
    One AnomalyEvent is created per breach instance (not per poll tick).
    """
    timestamp: datetime
    metric_name: str
    current_value: float
    threshold_value: float
    severity: Severity
    unit: str = ""
    dd_query: str = ""
    snapshot_url: str = ""      # filled in after get_metric_snapshot() call
    duration_minutes: float = 0.0  # how long the breach lasted

    def message(self) -> str:
        """Short Teams-ready description of this anomaly."""
        val = f"{self.current_value:.1f}{self.unit}"
        thr = f"{self.threshold_value:.1f}{self.unit}"
        dur = f" for {self.duration_minutes:.1f} min" if self.duration_minutes else ""
        return (
            f"{self.severity.value}: {self.metric_name} = {val} "
            f"(threshold {thr}){dur}"
        )


@dataclass
class LoadTestReport:
    """
    Everything Datadog captured for one CloudTest run window.
    Handed to the Confluence reporter and Jira defect writer.
    """
    run_id: str
    monitor_id: str
    window_start: datetime
    window_end: Optional[datetime]
    series: list[MetricSeries] = field(default_factory=list)
    anomalies: list[AnomalyEvent] = field(default_factory=list)

    @property
    def has_anomalies(self) -> bool:
        return bool(self.anomalies)

    @property
    def critical_anomalies(self) -> list[AnomalyEvent]:
        return [a for a in self.anomalies if a.severity == Severity.CRITICAL]

    def series_by_name(self, name: str) -> Optional[MetricSeries]:
        for s in self.series:
            if s.name == name:
                return s
        return None
