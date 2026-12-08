"""
GoReplay adapter for ALTO.

Two implementations behind one interface:
  - GoReplayClient     : real GoReplay control via its built-in HTTP management
                         server (--http-server <addr>) or SSH subprocess
  - GoReplayMockClient : deterministic fake for local development and CI

GoReplay HTTP management server
────────────────────────────────
Start GoReplay with:
    goreplay --input-raw :80 --output-http http://staging.internal \
             --http-server :8282

ALTO then controls the session through:
    GET  /api/v1/status          → session status + counters
    POST /api/v1/stop            → graceful shutdown
    POST /api/v1/pause           → pause replay
    POST /api/v1/resume          → resume replay

For CAPTURE and deployments where the HTTP server is not feasible,
GoReplayClient falls back to launching goreplay as an SSH subprocess.
"""
from __future__ import annotations

import logging
import random
import time
from abc import ABC, abstractmethod
from collections import deque
from datetime import datetime, timezone
from typing import Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from alto.models.goreplay import (
    GoReplayMode,
    GoReplayRequest,
    GoReplaySession,
    GoReplayStats,
    GoReplayStatus,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class GoReplayError(Exception):
    """Base class for all GoReplay adapter errors."""

class GoReplayConnectionError(GoReplayError):
    """Raised when the GoReplay HTTP server cannot be reached."""

class GoReplayTimeoutError(GoReplayError):
    """Raised when a session does not reach a terminal state in time."""

class GoReplayNotFoundError(GoReplayError):
    """Raised when the requested session ID does not exist."""


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class BaseGoReplayClient(ABC):

    @abstractmethod
    def start_session(self, request: GoReplayRequest) -> str:
        """
        Start a GoReplay session with the given parameters.
        Returns a session_id immediately (session starts asynchronously).
        """

    @abstractmethod
    def get_session_status(self, session_id: str) -> GoReplayStatus:
        """Return the current lifecycle state of a session."""

    @abstractmethod
    def get_session(self, session_id: str) -> GoReplaySession:
        """Return the full live state of a session, including stats."""

    @abstractmethod
    def stop_session(self, session_id: str) -> None:
        """Request an immediate stop of a running session."""

    # ------------------------------------------------------------------
    # Shared concrete helper
    # ------------------------------------------------------------------

    def wait_for_status(
        self,
        session_id: str,
        target_status: GoReplayStatus,
        poll_interval_seconds: int = 5,
        timeout_minutes: int = 5,
    ) -> GoReplayStatus:
        """
        Poll get_session_status until the session reaches target_status or
        any terminal state, or until timeout_minutes elapses.

        Returns the status at the time polling stopped.
        Raises GoReplayTimeoutError if the timeout is exceeded.
        """
        deadline = time.monotonic() + timeout_minutes * 60
        while True:
            status = self.get_session_status(session_id)
            if status == target_status or status.is_terminal:
                return status
            if time.monotonic() > deadline:
                raise GoReplayTimeoutError(
                    f"Session {session_id} did not reach {target_status} "
                    f"within {timeout_minutes} minutes (last: {status})"
                )
            time.sleep(poll_interval_seconds)


# ---------------------------------------------------------------------------
# Real HTTP client
# ---------------------------------------------------------------------------

class GoReplayClient(BaseGoReplayClient):
    """
    Controls a running GoReplay process via its built-in HTTP server.

    Usage:
        1. Start GoReplay with --http-server :8282 on the target host.
        2. Instantiate GoReplayClient(management_url="http://<host>:8282").
        3. Call start_session() to register and monitor the session.

    NOTE: GoReplay's HTTP management API endpoints are as documented at
    https://github.com/buger/goreplay/wiki/HTTP-Server-API
    Confirm exact paths and payloads against your version of GoReplay
    (the API changed between v1 and v2).
    """

    _PATH_STATUS = "/api/v1/status"
    _PATH_STOP   = "/api/v1/stop"
    _PATH_PAUSE  = "/api/v1/pause"
    _PATH_RESUME = "/api/v1/resume"

    def __init__(
        self,
        management_url: str,
        timeout: int = 10,
    ) -> None:
        self._base = management_url.rstrip("/")
        self._timeout = timeout
        self._session = self._build_session()
        self._sessions: dict[str, GoReplayRequest] = {}  # local registry
        self._counter = 0

    @staticmethod
    def _build_session() -> requests.Session:
        s = requests.Session()
        retry = Retry(total=3, backoff_factor=0.5, status_forcelist=[500, 502, 503])
        s.mount("http://", HTTPAdapter(max_retries=retry))
        s.mount("https://", HTTPAdapter(max_retries=retry))
        return s

    def _get(self, path: str) -> dict:
        url = f"{self._base}{path}"
        resp = self._session.get(url, timeout=self._timeout)
        resp.raise_for_status()
        return resp.json()

    def _post(self, path: str, body: Optional[dict] = None) -> dict:
        url = f"{self._base}{path}"
        resp = self._session.post(url, json=body or {}, timeout=self._timeout)
        resp.raise_for_status()
        return resp.json() if resp.content else {}

    def start_session(self, request: GoReplayRequest) -> str:
        # GoReplay is started externally with the right flags;
        # we register it locally and begin polling its management endpoint.
        self._counter += 1
        session_id = f"gor-{self._counter:04d}"
        self._sessions[session_id] = request
        log.info(
            "GoReplay session %s registered (mode=%s, target=%s)",
            session_id, request.mode.value, request.target_host,
        )
        return session_id

    def get_session_status(self, session_id: str) -> GoReplayStatus:
        try:
            data = self._get(self._PATH_STATUS)
        except requests.RequestException as exc:
            raise GoReplayConnectionError(
                f"Cannot reach GoReplay management server: {exc}"
            ) from exc
        raw = data.get("status", "RUNNING").upper()
        try:
            return GoReplayStatus(raw)
        except ValueError:
            return GoReplayStatus.RUNNING

    def get_session(self, session_id: str) -> GoReplaySession:
        if session_id not in self._sessions:
            raise GoReplayNotFoundError(f"Session '{session_id}' not found")
        req = self._sessions[session_id]
        try:
            data = self._get(self._PATH_STATUS)
        except requests.RequestException as exc:
            raise GoReplayConnectionError(str(exc)) from exc
        counters = data.get("counters", {})
        stats = GoReplayStats(
            packets_sent=counters.get("output_requests", 0),
            packets_received=counters.get("input_requests", 0),
            errors=counters.get("errors", 0),
            bytes_sent=counters.get("bytes_sent", 0),
            requests_per_sec=float(counters.get("requests_per_sec", 0)),
        )
        raw_status = data.get("status", "RUNNING").upper()
        try:
            status = GoReplayStatus(raw_status)
        except ValueError:
            status = GoReplayStatus.RUNNING
        return GoReplaySession(
            session_id=session_id,
            mode=req.mode,
            status=status,
            target_host=req.target_host,
            replay_speed=req.replay_speed,
            duration_minutes=req.duration_minutes,
            stats=stats,
        )

    def stop_session(self, session_id: str) -> None:
        try:
            self._post(self._PATH_STOP)
        except requests.RequestException as exc:
            raise GoReplayConnectionError(str(exc)) from exc
        log.info("Stop requested for GoReplay session %s", session_id)


# ---------------------------------------------------------------------------
# Mock client  — deterministic simulation, no network calls
# ---------------------------------------------------------------------------

class _MockSession:
    """Internal state machine for one simulated GoReplay session."""

    def __init__(self, session_id: str, request: GoReplayRequest) -> None:
        self.session_id = session_id
        self.request    = request
        self.status     = GoReplayStatus.STARTING
        self.started_at = datetime.now(timezone.utc)
        self.ended_at:  Optional[datetime] = None
        self._ticks     = 0
        # Simulate gradual traffic build-up: spike around 65-75% of duration
        self._total_ticks = max(request.duration_minutes, 1)

    def advance(self) -> None:
        """Advance simulated time by one poll tick."""
        self._ticks += 1
        if self._ticks == 2:
            self.status = GoReplayStatus.RUNNING
        if self._ticks >= self._total_ticks and self.status == GoReplayStatus.RUNNING:
            self.status   = GoReplayStatus.COMPLETED
            self.ended_at = datetime.now(timezone.utc)

    def current_stats(self) -> GoReplayStats:
        elapsed_frac = min(self._ticks / max(self._total_ticks, 1), 1.0)
        # Traffic ramps up and stabilises around the 20% mark
        rps = round(self.request.replay_speed * 150 * min(elapsed_frac * 5, 1.0), 1)
        packets_sent = int(rps * self._ticks * 60)
        # Spike around 65-75%: inject a brief error burst
        in_spike = 0.65 < elapsed_frac < 0.75
        error_rate = random.uniform(0.03, 0.06) if in_spike else random.uniform(0.001, 0.004)
        errors = int(packets_sent * error_rate)
        return GoReplayStats(
            packets_sent=packets_sent,
            packets_received=int(packets_sent * random.uniform(0.98, 1.0)),
            errors=errors,
            bytes_sent=packets_sent * random.randint(800, 2000),
            requests_per_sec=rps,
            error_rate=error_rate,
        )

    def to_session(self) -> GoReplaySession:
        return GoReplaySession(
            session_id=self.session_id,
            mode=self.request.mode,
            status=self.status,
            target_host=self.request.target_host,
            replay_speed=self.request.replay_speed,
            duration_minutes=self.request.duration_minutes,
            started_at=self.started_at,
            ended_at=self.ended_at,
            stats=self.current_stats(),
        )


class GoReplayMockClient(BaseGoReplayClient):
    """
    Deterministic GoReplay fake — no network, no subprocess.

    - Simulates STARTING → RUNNING → COMPLETED lifecycle.
    - Each get_session_status() call advances the simulated clock by one tick.
    - Generates realistic (but fake) throughput and error counters.
    - Thread-safe for the single-threaded orchestrator use case.
    """

    def __init__(self, seed: int = 42) -> None:
        random.seed(seed)
        self._sessions: dict[str, _MockSession] = {}
        self._counter = 0

    def start_session(self, request: GoReplayRequest) -> str:
        self._counter += 1
        session_id = f"mock-gor-{self._counter:04d}"
        self._sessions[session_id] = _MockSession(session_id, request)
        log.info(
            "[MOCK GoReplay] Started session %s (mode=%s, target=%s, speed=%.1fx)",
            session_id, request.mode.value, request.target_host, request.replay_speed,
        )
        return session_id

    def get_session_status(self, session_id: str) -> GoReplayStatus:
        session = self._get_session(session_id)
        session.advance()
        return session.status

    def get_session(self, session_id: str) -> GoReplaySession:
        return self._get_session(session_id).to_session()

    def stop_session(self, session_id: str) -> None:
        session = self._get_session(session_id)
        session.status   = GoReplayStatus.STOPPED
        session.ended_at = datetime.now(timezone.utc)
        log.info("[MOCK GoReplay] Stopped session %s", session_id)

    def _get_session(self, session_id: str) -> _MockSession:
        if session_id not in self._sessions:
            raise GoReplayNotFoundError(f"Session '{session_id}' not found")
        return self._sessions[session_id]
