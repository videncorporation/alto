"""
CloudTest adapter for ALTO.

Two implementations behind one interface:
  - CloudTestClient   : real Akamai CloudTest REST API
  - CloudTestMockClient: deterministic fake for local development and CI

Usage:
    # With real credentials
    from alto.adapters.cloudtest import CloudTestClient
    client = CloudTestClient(base_url="https://your-tenant.cloudtest.akamai.com", api_key="...")

    # During development (no credentials needed)
    from alto.adapters.cloudtest import CloudTestMockClient
    client = CloudTestMockClient()

Both share BaseCloudTestClient so the orchestrator never needs to know which is running.

NOTE: Akamai CloudTest REST API endpoint paths below are based on the SOASTA CloudTest
REST API specification. Confirm exact paths and auth scheme against your Akamai account's
API documentation before Week 1 go-live.  Search for "CloudTest REST API" in Akamai
TechDocs or contact your Akamai TAM.
"""
from __future__ import annotations

import logging
import math
import random
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from alto.models.test_run import (
    Composition,
    GridInfo,
    GridRequest,
    GridStatus,
    RampProfile,
    RunMetrics,
    RunRequest,
    RunResult,
    RunStatus,
)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class CloudTestError(Exception):
    """Base class for all CloudTest adapter errors."""

class CloudTestAuthError(CloudTestError):
    """Raised when authentication fails (401 / 403)."""

class CloudTestNotFoundError(CloudTestError):
    """Raised when a composition or run ID does not exist."""

class CloudTestTimeoutError(CloudTestError):
    """Raised when a run or grid does not reach the target state within the allowed window."""

class CloudTestGridError(CloudTestError):
    """Raised when grid provisioning or deprovisioning fails."""


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class BaseCloudTestClient(ABC):

    @abstractmethod
    def list_compositions(self) -> list[Composition]:
        """Return all compositions available in this CloudTest account."""

    @abstractmethod
    def find_composition(self, name: str) -> Composition:
        """
        Look up a composition by exact name (case-insensitive).
        Raises CloudTestNotFoundError when no match exists.
        """

    @abstractmethod
    def start_run(self, request: RunRequest) -> str:
        """
        Submit a composition run with the given parameters.
        Returns the run_id string immediately (run is asynchronous).
        """

    @abstractmethod
    def get_run_status(self, run_id: str) -> RunStatus:
        """Return the current lifecycle state of a run."""

    @abstractmethod
    def get_run_metrics(self, run_id: str) -> RunMetrics:
        """Return a real-time metrics snapshot for an active run."""

    @abstractmethod
    def get_run_result(self, run_id: str) -> RunResult:
        """Return the final aggregated result of a completed or aborted run."""

    @abstractmethod
    def stop_run(self, run_id: str) -> None:
        """Request an immediate stop of an active run."""

    # ------------------------------------------------------------------
    # Grid lifecycle
    # ------------------------------------------------------------------

    @abstractmethod
    def provision_grid(self, request: GridRequest) -> str:
        """
        Request provisioning of a load-generator grid.
        Returns grid_id immediately (provisioning is asynchronous).
        """

    @abstractmethod
    def get_grid_status(self, grid_id: str) -> GridStatus:
        """Return the current lifecycle state of a grid."""

    @abstractmethod
    def deprovision_grid(self, grid_id: str) -> None:
        """Begin teardown of a grid.  Returns immediately; poll with get_grid_status."""

    # ------------------------------------------------------------------
    # Convenience helpers shared by both implementations
    # ------------------------------------------------------------------

    def wait_for_grid(
        self,
        grid_id: str,
        target_status: GridStatus,
        poll_interval_seconds: int = 15,
        timeout_minutes: int = 15,
    ) -> GridStatus:
        """
        Poll get_grid_status until the grid reaches target_status or ERROR,
        or until timeout_minutes elapses.

        Returns the status at the time polling stopped.
        Raises CloudTestTimeoutError if the timeout is exceeded.
        """
        deadline = time.monotonic() + timeout_minutes * 60
        while True:
            status = self.get_grid_status(grid_id)
            log.debug("Grid %s status: %s", grid_id, status)
            if status == target_status or status == GridStatus.ERROR:
                return status
            if time.monotonic() > deadline:
                raise CloudTestTimeoutError(
                    f"Grid {grid_id} did not reach {target_status} within "
                    f"{timeout_minutes} minutes (last status: {status})"
                )
            time.sleep(poll_interval_seconds)

    def wait_for_status(
        self,
        run_id: str,
        target_status: RunStatus,
        poll_interval_seconds: int = 10,
        timeout_minutes: int = 5,
    ) -> RunStatus:
        """
        Poll get_run_status until the run reaches target_status or any terminal
        state, or until timeout_minutes elapses.

        Returns the status at the time polling stopped.
        Raises CloudTestTimeoutError if the timeout is exceeded.
        """
        deadline = time.monotonic() + timeout_minutes * 60
        while True:
            status = self.get_run_status(run_id)
            log.debug("Run %s status: %s", run_id, status)
            if status == target_status or status.is_terminal:
                return status
            if time.monotonic() > deadline:
                raise CloudTestTimeoutError(
                    f"Run {run_id} did not reach {target_status} within "
                    f"{timeout_minutes} minutes (last status: {status})"
                )
            time.sleep(poll_interval_seconds)


# ---------------------------------------------------------------------------
# Real HTTP client
# ---------------------------------------------------------------------------

# TODO: Replace these with the exact paths from Akamai CloudTest API docs.
# Base: https://{tenant}.cloudtest.akamai.com
_PATH_AUTH         = "/concerto/services/rest/users/authenticate"
_PATH_COMPOSITIONS = "/concerto/services/rest/composition"
_PATH_JOBS         = "/concerto/services/rest/job"
_PATH_JOB          = "/concerto/services/rest/job/{job_id}"
_PATH_RESULTS      = "/concerto/services/rest/result"


def _build_session(retries: int = 3) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=retries,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST", "PUT"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


class CloudTestClient(BaseCloudTestClient):
    """
    Real Akamai CloudTest REST client.

    Authentication uses a session token obtained at construction time.
    The token is re-used for the lifetime of the client object.

    Args:
        base_url: e.g. "https://your-tenant.cloudtest.akamai.com"
        api_key:  API key from the Akamai Portal (Load Testing API entitlement).
                  Some tenants use username/password instead — see _authenticate().
        timeout:  HTTP request timeout in seconds.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: int = 30,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout
        self._session = _build_session()
        self._session_token: Optional[str] = None
        self._authenticate()

    # ------------------------------------------------------------------
    # Auth
    # ------------------------------------------------------------------

    def _authenticate(self) -> None:
        # TODO: Confirm the auth scheme with your Akamai TAM.
        # Option A (API key header — most common):
        self._session.headers.update({
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        })
        # Option B (session token from login endpoint):
        # resp = self._session.post(
        #     self._base + _PATH_AUTH,
        #     json={"username": ..., "password": ...},
        #     timeout=self._timeout,
        # )
        # resp.raise_for_status()
        # self._session_token = resp.json()["sessionToken"]
        # self._session.headers["X-Auth-Token"] = self._session_token

    def _get(self, path: str, params: Optional[dict] = None) -> dict:
        url = self._base + path
        resp = self._session.get(url, params=params, timeout=self._timeout)
        self._raise_for_status(resp)
        return resp.json()

    def _post(self, path: str, body: dict) -> dict:
        url = self._base + path
        resp = self._session.post(url, json=body, timeout=self._timeout)
        self._raise_for_status(resp)
        return resp.json()

    def _put(self, path: str, body: dict) -> dict:
        url = self._base + path
        resp = self._session.put(url, json=body, timeout=self._timeout)
        self._raise_for_status(resp)
        return resp.json()

    @staticmethod
    def _raise_for_status(resp: requests.Response) -> None:
        if resp.status_code == 401:
            raise CloudTestAuthError("CloudTest authentication failed (401). Check your API key.")
        if resp.status_code == 403:
            raise CloudTestAuthError("CloudTest access denied (403). Check API key permissions.")
        if resp.status_code == 404:
            raise CloudTestNotFoundError(f"Resource not found: {resp.url}")
        resp.raise_for_status()

    # ------------------------------------------------------------------
    # Interface implementation
    # ------------------------------------------------------------------

    def list_compositions(self) -> list[Composition]:
        # TODO: adjust JSON field names to match actual CloudTest response schema
        data = self._get(_PATH_COMPOSITIONS)
        items = data if isinstance(data, list) else data.get("compositions", [])
        return [
            Composition(
                id=str(c["id"]),
                name=c["name"],
                description=c.get("description", ""),
                regions=c.get("regions", []),
            )
            for c in items
        ]

    def find_composition(self, name: str) -> Composition:
        compositions = self.list_compositions()
        for comp in compositions:
            if comp.name.lower() == name.lower():
                return comp
        raise CloudTestNotFoundError(
            f"No composition named '{name}'. "
            f"Available: {[c.name for c in compositions]}"
        )

    def start_run(self, request: RunRequest) -> str:
        # TODO: map RunRequest fields to the exact CloudTest job schema
        body = {
            "compositionId": request.composition_id,
            "region": request.region,
            "virtualUsers": request.ramp.target_vus,
            "rampDurationMinutes": request.ramp.ramp_duration_minutes,
            "holdDurationMinutes": request.ramp.hold_duration_minutes,
        }
        if request.stop_on_error_rate is not None:
            body["stopOnErrorRate"] = request.stop_on_error_rate
        data = self._post(_PATH_JOBS, body)
        run_id = str(data["id"])
        log.info(
            "Started run %s for composition '%s' (%d VUs, %s)",
            run_id,
            request.composition_name,
            request.ramp.target_vus,
            request.region,
        )
        return run_id

    def get_run_status(self, run_id: str) -> RunStatus:
        path = _PATH_JOB.format(job_id=run_id)
        data = self._get(path)
        raw = data.get("status", "UNKNOWN").upper()
        try:
            return RunStatus(raw)
        except ValueError:
            log.warning("Unknown CloudTest status '%s' — treating as RUNNING", raw)
            return RunStatus.RUNNING

    def get_run_metrics(self, run_id: str) -> RunMetrics:
        # TODO: CloudTest may expose real-time metrics under a different endpoint.
        # This polls the job resource and extracts whatever live stats it offers.
        path = _PATH_JOB.format(job_id=run_id)
        data = self._get(path)
        stats = data.get("liveStats", data)
        return RunMetrics(
            timestamp=datetime.now(timezone.utc),
            active_vus=stats.get("activeVirtualUsers", 0),
            throughput_rpm=float(stats.get("throughputRpm", 0)),
            p50_ms=float(stats.get("p50LatencyMs", 0)),
            p95_ms=float(stats.get("p95LatencyMs", 0)),
            p99_ms=float(stats.get("p99LatencyMs", 0)),
            error_rate=float(stats.get("errorRate", 0)),
            elapsed_minutes=float(stats.get("elapsedMinutes", 0)),
        )

    def get_run_result(self, run_id: str) -> RunResult:
        path = _PATH_JOB.format(job_id=run_id)
        data = self._get(path)
        # TODO: results may live under _PATH_RESULTS filtered by jobId
        return self._parse_result(run_id, data)

    @staticmethod
    def _parse_result(run_id: str, data: dict) -> RunResult:
        def _dt(val: Optional[str]) -> Optional[datetime]:
            if not val:
                return None
            return datetime.fromisoformat(val.replace("Z", "+00:00"))

        return RunResult(
            run_id=run_id,
            composition_id=str(data.get("compositionId", "")),
            composition_name=data.get("compositionName", ""),
            status=RunStatus(data.get("status", "COMPLETED").upper()),
            region=data.get("region", ""),
            started_at=_dt(data.get("startTime")) or datetime.now(timezone.utc),
            ended_at=_dt(data.get("endTime")),
            peak_vus=data.get("peakVirtualUsers", 0),
            avg_throughput_rpm=float(data.get("avgThroughputRpm", 0)),
            avg_p50_ms=float(data.get("avgP50LatencyMs", 0)),
            avg_p95_ms=float(data.get("avgP95LatencyMs", 0)),
            avg_p99_ms=float(data.get("avgP99LatencyMs", 0)),
            overall_error_rate=float(data.get("overallErrorRate", 0)),
        )

    def stop_run(self, run_id: str) -> None:
        path = _PATH_JOB.format(job_id=run_id)
        self._put(path, {"status": "STOPPING"})
        log.info("Stop requested for run %s", run_id)

    # ------------------------------------------------------------------
    # Grid lifecycle — real API
    # ------------------------------------------------------------------
    # TODO: replace paths and field names with the exact CloudTest Grid API
    # schema once confirmed with your Akamai TAM.
    _PATH_GRIDS = "/concerto/services/rest/grid"
    _PATH_GRID  = "/concerto/services/rest/grid/{grid_id}"

    def provision_grid(self, request: GridRequest) -> str:
        body = {
            "region": request.region,
            "nodeCount": request.node_count,
            "provider": request.provider,
            "instanceType": request.instance_type,
        }
        if request.name:
            body["name"] = request.name
        data = self._post(self._PATH_GRIDS, body)
        grid_id = str(data["id"])
        log.info(
            "Provisioning grid %s (%d nodes, %s, %s)",
            grid_id, request.node_count, request.provider, request.region,
        )
        return grid_id

    def get_grid_status(self, grid_id: str) -> GridStatus:
        path = self._PATH_GRID.format(grid_id=grid_id)
        data = self._get(path)
        raw = data.get("status", "PROVISIONING").upper()
        try:
            return GridStatus(raw)
        except ValueError:
            log.warning("Unknown grid status '%s' — treating as PROVISIONING", raw)
            return GridStatus.PROVISIONING

    def deprovision_grid(self, grid_id: str) -> None:
        path = self._PATH_GRID.format(grid_id=grid_id)
        self._put(path, {"status": "STOPPING"})
        log.info("Deprovisioning grid %s", grid_id)


# ---------------------------------------------------------------------------
# Mock client  — full deterministic simulation, no network calls
# ---------------------------------------------------------------------------

class _MockGrid:
    """Internal state machine for one simulated grid."""

    def __init__(self, grid_id: str, request: GridRequest) -> None:
        self.grid_id = grid_id
        self.request = request
        self.status = GridStatus.PROVISIONING
        self.provisioned_at: Optional[datetime] = None
        self._ticks = 0            # each get_grid_status call advances state

    def advance(self) -> None:
        self._ticks += 1
        if self._ticks >= 2 and self.status == GridStatus.PROVISIONING:
            self.status = GridStatus.READY
            self.provisioned_at = datetime.now(timezone.utc)
        elif self._ticks >= 1 and self.status == GridStatus.STOPPING:
            self.status = GridStatus.STOPPED

    def to_info(self) -> GridInfo:
        return GridInfo(
            grid_id=self.grid_id,
            name=self.request.name or self.grid_id,
            status=self.status,
            region=self.request.region,
            node_count=self.request.node_count,
            provisioned_at=self.provisioned_at,
        )


class _MockRun:
    """Internal state machine for one simulated run."""

    def __init__(self, run_id: str, request: RunRequest) -> None:
        self.run_id = run_id
        self.request = request
        self.status = RunStatus.STARTING
        self.started_at = datetime.now(timezone.utc)
        self.ended_at: Optional[datetime] = None
        self._ticks = 0            # each call to get_run_metrics advances time
        self._aborted = False
        self._snapshots: list[RunMetrics] = []

    def advance(self) -> None:
        """Move the simulated run forward by one polling tick (~60 s of simulated time)."""
        self._ticks += 1
        ramp = self.request.ramp
        total_ticks = ramp.total_duration_minutes  # 1 tick ≈ 1 simulated minute

        if self._ticks == 2:
            self.status = RunStatus.RUNNING
        if self._ticks >= total_ticks and not self._aborted:
            self.status = RunStatus.COMPLETED
            self.ended_at = datetime.now(timezone.utc)

    def current_metrics(self) -> RunMetrics:
        ramp = self.request.ramp
        elapsed = min(self._ticks, ramp.total_duration_minutes)
        # VU ramp curve
        if elapsed <= ramp.ramp_duration_minutes and ramp.ramp_duration_minutes > 0:
            active_vus = int(ramp.target_vus * elapsed / ramp.ramp_duration_minutes)
        else:
            active_vus = ramp.target_vus

        # Simulate a latency spike around 70% of hold phase
        hold_elapsed = max(0, elapsed - ramp.ramp_duration_minutes)
        spike_window = (
            ramp.hold_duration_minutes * 0.65 < hold_elapsed < ramp.hold_duration_minutes * 0.75
        )
        p99 = 1840.0 if spike_window else random.uniform(300, 450)
        error_rate = 0.024 if spike_window else random.uniform(0.001, 0.003)

        metrics = RunMetrics(
            timestamp=datetime.now(timezone.utc),
            active_vus=active_vus,
            throughput_rpm=active_vus * 5.5 + random.uniform(-50, 50),
            p50_ms=random.uniform(130, 160),
            p95_ms=random.uniform(220, 280),
            p99_ms=p99,
            error_rate=error_rate,
            elapsed_minutes=float(elapsed),
        )
        self._snapshots.append(metrics)
        return metrics

    def to_result(self) -> RunResult:
        snaps = self._snapshots or [self.current_metrics()]
        return RunResult(
            run_id=self.run_id,
            composition_id=self.request.composition_id,
            composition_name=self.request.composition_name,
            status=self.status,
            region=self.request.region,
            started_at=self.started_at,
            ended_at=self.ended_at or datetime.now(timezone.utc),
            peak_vus=self.request.ramp.target_vus,
            avg_throughput_rpm=float(
                sum(s.throughput_rpm for s in snaps) / len(snaps)
            ),
            avg_p50_ms=float(sum(s.p50_ms for s in snaps) / len(snaps)),
            avg_p95_ms=float(sum(s.p95_ms for s in snaps) / len(snaps)),
            avg_p99_ms=float(sum(s.p99_ms for s in snaps) / len(snaps)),
            overall_error_rate=float(
                sum(s.error_rate for s in snaps) / len(snaps)
            ),
            metrics_snapshots=snaps,
        )


_MOCK_COMPOSITIONS = [
    Composition(id="comp-001", name="Checkout Flow", description="End-to-end checkout", regions=["us-east-1", "eu-west-1"]),
    Composition(id="comp-002", name="Search API",    description="Product search load",  regions=["us-east-1", "ap-southeast-1"]),
    Composition(id="comp-003", name="Login Burst",   description="Auth service spike",    regions=["us-east-1", "us-west-2"]),
    Composition(id="comp-004", name="Homepage",      description="CDN + SSR pages",       regions=["us-east-1", "eu-west-1", "ap-southeast-1"]),
]


class CloudTestMockClient(BaseCloudTestClient):
    """
    Deterministic CloudTest fake.

    - No network calls.
    - Simulates a realistic run with a latency spike around the 70% mark of the
      hold phase, so the anomaly detection path is exercised during development.
    - Instant returns (no sleeps); the orchestrator controls pacing.
    - Thread-safe for the single-threaded orchestrator use case.
    """

    def __init__(self, seed: int = 42) -> None:
        random.seed(seed)
        self._runs: dict[str, _MockRun] = {}
        self._run_counter = 0
        self._grids: dict[str, _MockGrid] = {}
        self._grid_counter = 0

    def list_compositions(self) -> list[Composition]:
        return list(_MOCK_COMPOSITIONS)

    def find_composition(self, name: str) -> Composition:
        for comp in _MOCK_COMPOSITIONS:
            if comp.name.lower() == name.lower():
                return comp
        raise CloudTestNotFoundError(
            f"No composition named '{name}'. "
            f"Available: {[c.name for c in _MOCK_COMPOSITIONS]}"
        )

    def start_run(self, request: RunRequest) -> str:
        self._run_counter += 1
        run_id = f"mock-run-{self._run_counter:04d}"
        self._runs[run_id] = _MockRun(run_id, request)
        log.info(
            "[MOCK] Started run %s for '%s' (%d VUs, %s)",
            run_id,
            request.composition_name,
            request.ramp.target_vus,
            request.region,
        )
        return run_id

    def get_run_status(self, run_id: str) -> RunStatus:
        run = self._get_run(run_id)
        run.advance()
        return run.status

    def get_run_metrics(self, run_id: str) -> RunMetrics:
        run = self._get_run(run_id)
        return run.current_metrics()

    def get_run_result(self, run_id: str) -> RunResult:
        run = self._get_run(run_id)
        return run.to_result()

    def stop_run(self, run_id: str) -> None:
        run = self._get_run(run_id)
        run.status = RunStatus.ABORTED
        run.ended_at = datetime.now(timezone.utc)
        run._aborted = True
        log.info("[MOCK] Aborted run %s", run_id)

    # ------------------------------------------------------------------
    # Grid lifecycle — mock
    # ------------------------------------------------------------------

    def provision_grid(self, request: GridRequest) -> str:
        self._grid_counter += 1
        grid_id = f"mock-grid-{self._grid_counter:04d}"
        self._grids[grid_id] = _MockGrid(grid_id, request)
        log.info(
            "[MOCK] Provisioning grid %s (%d nodes, %s, %s)",
            grid_id, request.node_count, request.provider, request.region,
        )
        return grid_id

    def get_grid_status(self, grid_id: str) -> GridStatus:
        grid = self._get_grid(grid_id)
        grid.advance()
        return grid.status

    def deprovision_grid(self, grid_id: str) -> None:
        grid = self._get_grid(grid_id)
        grid.status = GridStatus.STOPPING
        log.info("[MOCK] Deprovisioning grid %s", grid_id)

    def _get_run(self, run_id: str) -> _MockRun:
        if run_id not in self._runs:
            raise CloudTestNotFoundError(f"Run '{run_id}' not found")
        return self._runs[run_id]

    def _get_grid(self, grid_id: str) -> _MockGrid:
        if grid_id not in self._grids:
            raise CloudTestNotFoundError(f"Grid '{grid_id}' not found")
        return self._grids[grid_id]
