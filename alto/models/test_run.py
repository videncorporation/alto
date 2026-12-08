"""
Dataclasses for all CloudTest domain objects used by ALTO.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class GridStatus(str, Enum):
    """Lifecycle states of a CloudTest load-generator grid."""
    PROVISIONING = "PROVISIONING"
    READY        = "READY"
    STOPPING     = "STOPPING"
    STOPPED      = "STOPPED"
    ERROR        = "ERROR"

    @property
    def is_terminal(self) -> bool:
        return self in (GridStatus.STOPPED, GridStatus.ERROR)

    @property
    def is_ready(self) -> bool:
        return self == GridStatus.READY


@dataclass
class GridRequest:
    """
    Parameters for provisioning a CloudTest load-generator grid.

    region        : CloudTest/cloud-provider region (e.g. "us-east-1")
    node_count    : number of load-generator nodes to provision
    provider      : cloud provider ("aws", "azure", "gcp")
    instance_type : node machine type (provider-specific)
    name          : optional label shown in the CloudTest UI
    """
    region:        str
    node_count:    int           = 10
    provider:      str           = "aws"
    instance_type: str           = "c5.2xlarge"
    name:          str           = ""


@dataclass
class GridInfo:
    """Live state of a provisioned grid returned by CloudTest."""
    grid_id:        str
    name:           str
    status:         GridStatus
    region:         str
    node_count:     int
    provisioned_at: Optional[datetime] = None


class RunStatus(str, Enum):
    """Lifecycle states returned by CloudTest for a composition run."""
    PENDING = "PENDING"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    STOPPING = "STOPPING"
    COMPLETED = "COMPLETED"
    ABORTED = "ABORTED"
    FAILED = "FAILED"

    @property
    def is_terminal(self) -> bool:
        return self in (RunStatus.COMPLETED, RunStatus.ABORTED, RunStatus.FAILED)

    @property
    def is_active(self) -> bool:
        return self in (RunStatus.STARTING, RunStatus.RUNNING, RunStatus.STOPPING)


@dataclass
class Composition:
    """A named test scenario configured in CloudTest."""
    id: str
    name: str
    description: str = ""
    regions: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        return f"{self.name} (id={self.id})"


@dataclass
class RampProfile:
    """
    How virtual users are injected.

    Example: 500 target VUs, ramp_duration_minutes=10 means +50 VUs/min.
    If ramp_duration_minutes is 0, all VUs inject immediately.
    """
    target_vus: int
    ramp_duration_minutes: int = 10
    hold_duration_minutes: int = 30

    @property
    def total_duration_minutes(self) -> int:
        return self.ramp_duration_minutes + self.hold_duration_minutes

    def vus_per_minute(self) -> float:
        if self.ramp_duration_minutes == 0:
            return float(self.target_vus)
        return self.target_vus / self.ramp_duration_minutes


@dataclass
class RunRequest:
    """Parameters an SRE supplies to start a composition run."""
    composition_id: str
    composition_name: str
    ramp: RampProfile
    region: str
    grid_id: str = ""                            # set after grid is provisioned
    stop_on_error_rate: Optional[float] = None  # e.g. 0.05 = abort if error rate > 5%


@dataclass
class RunMetrics:
    """Point-in-time metrics snapshot from a live or completed run."""
    timestamp: datetime
    active_vus: int
    throughput_rpm: float          # requests per minute
    p50_ms: float
    p95_ms: float
    p99_ms: float
    error_rate: float              # 0.0 – 1.0
    elapsed_minutes: float

    def is_anomalous(
        self,
        p99_threshold_ms: float = 1000.0,
        error_rate_threshold: float = 0.02,
    ) -> bool:
        return self.p99_ms > p99_threshold_ms or self.error_rate > error_rate_threshold

    def summary(self) -> str:
        return (
            f"{self.active_vus} VUs · "
            f"{self.throughput_rpm:,.0f} req/min · "
            f"p50={self.p50_ms:.0f}ms · p99={self.p99_ms:.0f}ms · "
            f"errors={self.error_rate:.1%}"
        )


@dataclass
class RunResult:
    """Final result returned when a run reaches a terminal state."""
    run_id: str
    composition_id: str
    composition_name: str
    status: RunStatus
    region: str
    started_at: datetime
    ended_at: Optional[datetime]
    peak_vus: int
    avg_throughput_rpm: float
    avg_p50_ms: float
    avg_p95_ms: float
    avg_p99_ms: float
    overall_error_rate: float
    metrics_snapshots: list[RunMetrics] = field(default_factory=list)

    @property
    def duration_minutes(self) -> float:
        if self.ended_at is None:
            return 0.0
        delta = self.ended_at - self.started_at
        return delta.total_seconds() / 60

    def passed_slo(
        self,
        p99_threshold_ms: float = 1000.0,
        error_rate_threshold: float = 0.02,
    ) -> bool:
        return (
            self.avg_p99_ms <= p99_threshold_ms
            and self.overall_error_rate <= error_rate_threshold
        )
