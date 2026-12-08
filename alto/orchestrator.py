"""
ALTO Orchestrator — central state machine that ties all adapters together.

Flow for one load-test session
──────────────────────────────
  SRE types an instruction in Teams
      ↓
  NLU parses it into a RunRequest
      ↓
  Bot posts confirmation card; waits for SRE "yes" / "no"
      ↓  (yes)
  CloudTest run starts → Teams "run started" card
      ↓
  Datadog monitor created; polling loop:
    • every poll_interval_seconds:
        – get CloudTest status
        – poll Datadog for anomalies
        – for each NEW anomaly:
            → Teams anomaly alert card
            → Jira defect filed
      (loop until run reaches a terminal status)
      ↓
  CloudTest run result retrieved
      ↓
  Confluence report page published
      ↓
  Teams "run complete" card  |  Datadog monitor deleted
      ↓
  SessionResult returned to caller

Safety rule: a composition is NEVER triggered without an explicit
SRE confirmation message in Teams.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from alto.adapters.cloudtest import BaseCloudTestClient, CloudTestNotFoundError, CloudTestGridError
from alto.adapters.confluence import BaseConfluenceClient
from alto.adapters.datadog import BaseDatadogClient
from alto.adapters.goreplay import BaseGoReplayClient
from alto.adapters.jira import BaseJiraClient
from alto.adapters.teams import BaseTeamsClient
from alto.models.datadog import (
    DEFAULT_THRESHOLDS,
    AnomalyEvent,
    LoadTestReport,
    MetricSeries,
    MonitorConfig,
)
from alto.models.goreplay import GoReplayRequest, GoReplayStatus
from alto.models.test_run import GridRequest, GridStatus, RampProfile, RunRequest, RunStatus
from alto.nlu import BaseNlu, GoReplayNlu, GoReplayNluResult, NluResult, RegexNlu, is_goreplay_instruction

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------

class OrchestratorState(str, Enum):
    IDLE                  = "IDLE"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    RUNNING               = "RUNNING"
    COMPLETING            = "COMPLETING"
    DONE                  = "DONE"
    CANCELLED             = "CANCELLED"
    ERROR                 = "ERROR"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class OrchestratorConfig:
    """
    Runtime configuration for one ALTO session.

    channel_id                 : Teams channel where the bot listens and posts
    project_key                : Jira project key for defect creation
    space_key                  : Confluence space key for report pages
    parent_page_id             : Confluence parent page (empty = space root)
    poll_interval_seconds      : seconds between CloudTest + Datadog polls
                                 (set to 0 in tests for instant advancement)
    confirmation_timeout_polls : how many poll ticks to wait for SRE confirmation
                                 before giving up (default 60 × 5s = 5 minutes)
    max_poll_iterations        : hard cap on the polling loop (safety net)
    """
    channel_id: str
    project_key: str
    space_key: str
    parent_page_id: str = ""
    poll_interval_seconds: float = 5.0
    confirmation_timeout_polls: int = 60
    max_poll_iterations: int = 1000
    # Grid provisioning defaults
    grid_node_count: int = 10
    grid_provider: str = "aws"
    grid_instance_type: str = "c5.2xlarge"


# ---------------------------------------------------------------------------
# Session result
# ---------------------------------------------------------------------------

@dataclass
class SessionResult:
    """
    Outcome of one complete ALTO session (instruction → run → reports).
    """
    state: OrchestratorState
    run_id: str = ""
    grid_id: str = ""
    goreplay_session_id: str = ""
    slo_passed: bool = False
    anomaly_count: int = 0
    jira_issues: list[str] = field(default_factory=list)
    confluence_page_url: str = ""
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class ALTOOrchestrator:
    """
    Ties CloudTest, Datadog, Teams, Jira, and Confluence together.

    Instantiate with concrete (or mock) implementations of each adapter;
    the orchestrator never imports a specific implementation directly.
    """

    def __init__(
        self,
        config: OrchestratorConfig,
        cloudtest: BaseCloudTestClient,
        datadog: BaseDatadogClient,
        teams: BaseTeamsClient,
        jira: BaseJiraClient,
        confluence: BaseConfluenceClient,
        nlu: Optional[BaseNlu] = None,
        goreplay: Optional[BaseGoReplayClient] = None,
    ) -> None:
        self._config     = config
        self._cloudtest  = cloudtest
        self._datadog    = datadog
        self._teams      = teams
        self._jira       = jira
        self._confluence = confluence
        self._nlu        = nlu or RegexNlu()
        self._goreplay   = goreplay
        self._gor_nlu    = GoReplayNlu()
        self._state      = OrchestratorState.IDLE

    @property
    def state(self) -> OrchestratorState:
        return self._state

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def handle_instruction(
        self,
        instruction_text: str,
        channel_id: Optional[str] = None,
    ) -> SessionResult:
        """
        Process one SRE instruction through the full session lifecycle.

        instruction_text : the raw message text received from the Teams webhook
        channel_id       : override config.channel_id for this call (optional)
        """
        channel = channel_id or self._config.channel_id
        self._state = OrchestratorState.IDLE

        # 1a. Route GoReplay instructions before CloudTest NLU
        if is_goreplay_instruction(instruction_text):
            return self._handle_goreplay_instruction(instruction_text, channel)

        # 1b. NLU parse (CloudTest path)
        nlu_result = self._nlu.parse(instruction_text)
        if nlu_result is None:
            self._teams.send_text(
                channel,
                "Sorry, I could not understand that instruction. "
                "Try: 'run Checkout Flow with 500 VUs, 10 min ramp, 25 min hold'.",
            )
            self._state = OrchestratorState.ERROR
            return SessionResult(
                state=OrchestratorState.ERROR,
                error="NLU could not parse instruction",
            )

        # 2. Find composition (validate it exists)
        try:
            composition = self._cloudtest.find_composition(nlu_result.composition_name)
        except CloudTestNotFoundError:
            compositions = self._cloudtest.list_compositions()
            names = ", ".join(f"'{c.name}'" for c in compositions)
            self._teams.send_text(
                channel,
                f"Composition '{nlu_result.composition_name}' not found. "
                f"Available: {names}",
            )
            self._state = OrchestratorState.ERROR
            return SessionResult(
                state=OrchestratorState.ERROR,
                error=f"Composition '{nlu_result.composition_name}' not found",
            )

        # 3. Build RunRequest
        ramp = RampProfile(
            target_vus=nlu_result.target_vus,
            ramp_duration_minutes=nlu_result.ramp_minutes,
            hold_duration_minutes=nlu_result.hold_minutes,
        )
        run_request = RunRequest(
            composition_id=composition.id,
            composition_name=composition.name,
            ramp=ramp,
            region=nlu_result.region,
        )

        # 4. Post confirmation request
        self._state = OrchestratorState.AWAITING_CONFIRMATION
        total_min = ramp.total_duration_minutes
        self._teams.send_text(
            channel,
            f"Ready to run '{composition.name}': "
            f"{ramp.target_vus} VUs, "
            f"{ramp.ramp_duration_minutes} min ramp + "
            f"{ramp.hold_duration_minutes} min hold "
            f"({total_min} min total). "
            f"Reply YES to confirm or NO to cancel.",
        )

        # 5. Wait for SRE confirmation
        confirmed = self._await_confirmation(channel)
        if not confirmed:
            self._teams.send_text(channel, "Load test session cancelled.")
            self._state = OrchestratorState.CANCELLED
            return SessionResult(
                state=OrchestratorState.CANCELLED,
                error="Cancelled by SRE or confirmation timed out",
            )

        # 6. Execute the run
        return self._execute_run(run_request, channel)

    # ------------------------------------------------------------------
    # GoReplay path
    # ------------------------------------------------------------------

    def _handle_goreplay_instruction(
        self,
        instruction_text: str,
        channel_id: str,
    ) -> SessionResult:
        """Handle an SRE instruction that targets GoReplay traffic replay/mirror."""
        if self._goreplay is None:
            self._teams.send_text(
                channel_id,
                "GoReplay is not configured for this ALTO instance. "
                "Ask your DevOps team to wire up the GoReplay adapter.",
            )
            self._state = OrchestratorState.ERROR
            return SessionResult(
                state=OrchestratorState.ERROR,
                error="GoReplay adapter not configured",
            )

        gor_result = self._gor_nlu.parse(instruction_text)
        if gor_result is None:
            self._teams.send_text(
                channel_id,
                "Sorry, I could not parse that GoReplay instruction. "
                "Try: 'replay checkout traffic at 2x speed for 30 minutes to http://staging'.",
            )
            self._state = OrchestratorState.ERROR
            return SessionResult(
                state=OrchestratorState.ERROR,
                error="GoReplay NLU could not parse instruction",
            )

        req = gor_result.request
        self._state = OrchestratorState.AWAITING_CONFIRMATION
        self._teams.send_text(
            channel_id,
            f"Ready to {req.mode.value.lower()} traffic "
            f"({req.replay_speed}x speed, {req.duration_minutes} min"
            + (f", target: {req.target_host}" if req.target_host else "")
            + f"). Reply YES to confirm or NO to cancel.",
        )

        confirmed = self._await_confirmation(channel_id)
        if not confirmed:
            self._teams.send_text(channel_id, "GoReplay session cancelled.")
            self._state = OrchestratorState.CANCELLED
            return SessionResult(
                state=OrchestratorState.CANCELLED,
                error="Cancelled by SRE or confirmation timed out",
            )

        return self._execute_goreplay_session(req, channel_id)

    def _execute_goreplay_session(
        self,
        request: GoReplayRequest,
        channel_id: str,
    ) -> SessionResult:
        self._state = OrchestratorState.RUNNING
        all_anomalies = []
        jira_issues:  list[str] = []
        seen_anomaly_keys: set[str] = set()

        window_start    = datetime.now(timezone.utc)
        window_start_ts = int(window_start.timestamp())

        # --- Start GoReplay session ---
        session_id = self._goreplay.start_session(request)
        log.info(
            "ALTO: started GoReplay session %s (mode=%s, target=%s)",
            session_id, request.mode.value, request.target_host,
        )

        self._goreplay.wait_for_status(
            session_id,
            GoReplayStatus.RUNNING,
            poll_interval_seconds=max(1, int(self._config.poll_interval_seconds)),
            timeout_minutes=5,
        )

        # --- Create Datadog monitor ---
        from alto.models.datadog import DEFAULT_THRESHOLDS, AnomalyEvent, LoadTestReport, MonitorConfig
        monitor_config = MonitorConfig(
            thresholds=DEFAULT_THRESHOLDS,
            service_tag="service:*",
            run_id=session_id,
        )
        monitor_id = self._datadog.create_monitor(monitor_config)

        self._teams.send_text(
            channel_id,
            f"🔁 GoReplay session `{session_id}` running — "
            f"{request.mode.value} at {request.replay_speed}x speed for "
            f"{request.duration_minutes} min"
            + (f" → {request.target_host}" if request.target_host else "") + ".",
        )

        # --- Polling loop ---
        all_series = []
        for _ in range(self._config.max_poll_iterations):
            status = self._goreplay.get_session_status(session_id)
            if status.is_terminal:
                log.info("ALTO: GoReplay session %s reached %s", session_id, status)
                break

            series, anomalies = self._datadog.poll_once(monitor_config, window_start_ts)
            all_series = series

            for anomaly in anomalies:
                dedupe_key = f"{anomaly.metric_name}:{anomaly.severity.value}"
                if dedupe_key in seen_anomaly_keys:
                    continue
                seen_anomaly_keys.add(dedupe_key)
                all_anomalies.append(anomaly)

                self._teams.post_anomaly_alert(
                    channel_id=channel_id,
                    run_id=session_id,
                    metric_name=anomaly.metric_name,
                    current_value=anomaly.current_value,
                    threshold_value=anomaly.threshold_value,
                    severity=anomaly.severity.value,
                    unit=anomaly.unit,
                    snapshot_url=anomaly.snapshot_url,
                )
                issue = self._jira.create_anomaly_defect(
                    anomaly=anomaly,
                    run_id=session_id,
                    composition_name=f"GoReplay {request.mode.value}",
                    project_key=self._config.project_key,
                )
                jira_issues.append(issue.key)

            self._sleep(self._config.poll_interval_seconds)

        # --- Final result ---
        window_end = datetime.now(timezone.utc)
        gor_session = self._goreplay.get_session(session_id)
        slo_passed  = len(all_anomalies) == 0

        report = LoadTestReport(
            run_id=session_id,
            monitor_id=monitor_id,
            window_start=window_start,
            window_end=window_end,
            series=all_series,
            anomalies=all_anomalies,
        )

        self._state = OrchestratorState.COMPLETING
        duration_min = gor_session.elapsed_minutes

        confluence_page = self._confluence.publish_load_test_report(
            space_key=self._config.space_key,
            parent_id=self._config.parent_page_id,
            run_id=session_id,
            composition_name=f"GoReplay {request.mode.value} — {request.label or request.target_host}",
            duration_minutes=duration_min,
            slo_passed=slo_passed,
            report=report,
            target_vus=0,
            ramp_minutes=0,
            hold_minutes=request.duration_minutes,
            region="",
        )

        critical_count = sum(1 for a in all_anomalies if a.severity.value == "CRITICAL")
        self._teams.post_run_complete(
            channel_id=channel_id,
            run_id=session_id,
            composition_name=f"GoReplay {request.mode.value}",
            duration_minutes=duration_min,
            slo_passed=slo_passed,
            anomaly_count=len(all_anomalies),
            critical_count=critical_count,
            report_url=confluence_page.url,
        )

        self._datadog.delete_monitor(monitor_id)
        log.info(
            "ALTO: GoReplay session %s complete, SLO %s",
            session_id, "PASSED" if slo_passed else "FAILED",
        )
        self._state = OrchestratorState.DONE
        return SessionResult(
            state=OrchestratorState.DONE,
            goreplay_session_id=session_id,
            slo_passed=slo_passed,
            anomaly_count=len(all_anomalies),
            jira_issues=jira_issues,
            confluence_page_url=confluence_page.url,
        )

    # ------------------------------------------------------------------
    # Confirmation wait
    # ------------------------------------------------------------------

    def _await_confirmation(self, channel_id: str) -> bool:
        """
        Poll Teams for a confirmation or rejection message.
        Returns True on confirmation, False on rejection or timeout.
        """
        for _ in range(self._config.confirmation_timeout_polls):
            msgs = self._teams.get_pending_messages(channel_id)
            for msg in msgs:
                if msg.is_confirmation():
                    return True
                if msg.is_rejection():
                    return False
            self._sleep(self._config.poll_interval_seconds)
        log.warning("Confirmation timed out after %d polls", self._config.confirmation_timeout_polls)
        return False

    # ------------------------------------------------------------------
    # Run execution
    # ------------------------------------------------------------------

    def _execute_run(
        self,
        run_request: RunRequest,
        channel_id: str,
    ) -> SessionResult:
        self._state = OrchestratorState.RUNNING

        all_series:   list[MetricSeries]  = []
        all_anomalies: list[AnomalyEvent] = []
        jira_issues:   list[str]          = []
        seen_anomaly_keys: set[str]       = set()

        window_start    = datetime.now(timezone.utc)
        window_start_ts = int(window_start.timestamp())

        # --- Provision grid ---
        grid_request = GridRequest(
            region=run_request.region or "us-east-1",
            node_count=self._config.grid_node_count,
            provider=self._config.grid_provider,
            instance_type=self._config.grid_instance_type,
            name=f"alto-{run_request.composition_name.lower().replace(' ', '-')}",
        )
        self._teams.send_text(
            channel_id,
            f"Provisioning grid ({grid_request.node_count} nodes, "
            f"{grid_request.provider}/{grid_request.instance_type}, "
            f"{grid_request.region})…",
        )
        grid_id = self._cloudtest.provision_grid(grid_request)
        self._cloudtest.wait_for_grid(
            grid_id,
            GridStatus.READY,
            poll_interval_seconds=max(1, int(self._config.poll_interval_seconds)),
            timeout_minutes=15,
        )
        log.info("ALTO: grid %s ready", grid_id)
        run_request.grid_id = grid_id

        # --- Start run ---
        run_id = self._cloudtest.start_run(run_request)
        log.info("ALTO: started run %s for '%s'", run_id, run_request.composition_name)

        # Wait until RUNNING (brief ramp-up)
        self._cloudtest.wait_for_status(
            run_id,
            RunStatus.RUNNING,
            poll_interval_seconds=max(1, int(self._config.poll_interval_seconds)),
            timeout_minutes=5,
        )

        # --- Create Datadog monitor ---
        monitor_config = MonitorConfig(
            thresholds=DEFAULT_THRESHOLDS,
            service_tag="service:*",
            run_id=run_id,
        )
        monitor_id = self._datadog.create_monitor(monitor_config)

        # --- Teams: run started card ---
        self._teams.post_run_started(
            channel_id=channel_id,
            run_id=run_id,
            composition_name=run_request.composition_name,
            target_vus=run_request.ramp.target_vus,
            ramp_minutes=run_request.ramp.ramp_duration_minutes,
            hold_minutes=run_request.ramp.hold_duration_minutes,
            region=run_request.region or "",
        )

        # --- Polling loop ---
        for _ in range(self._config.max_poll_iterations):
            status = self._cloudtest.get_run_status(run_id)
            if status.is_terminal:
                log.info("ALTO: run %s reached terminal status %s", run_id, status)
                break

            # Advance metrics (drives mock state machine)
            self._cloudtest.get_run_metrics(run_id)

            # Datadog poll
            series, anomalies = self._datadog.poll_once(monitor_config, window_start_ts)
            all_series = series  # keep latest snapshot

            # Process new anomalies
            for anomaly in anomalies:
                dedupe_key = f"{anomaly.metric_name}:{anomaly.severity.value}"
                if dedupe_key in seen_anomaly_keys:
                    continue
                seen_anomaly_keys.add(dedupe_key)
                all_anomalies.append(anomaly)

                # Teams alert
                self._teams.post_anomaly_alert(
                    channel_id=channel_id,
                    run_id=run_id,
                    metric_name=anomaly.metric_name,
                    current_value=anomaly.current_value,
                    threshold_value=anomaly.threshold_value,
                    severity=anomaly.severity.value,
                    unit=anomaly.unit,
                    snapshot_url=anomaly.snapshot_url,
                )
                log.info("ALTO: anomaly %s — filing Jira defect", anomaly.metric_name)

                # Jira defect
                issue = self._jira.create_anomaly_defect(
                    anomaly=anomaly,
                    run_id=run_id,
                    composition_name=run_request.composition_name,
                    project_key=self._config.project_key,
                )
                jira_issues.append(issue.key)

            self._sleep(self._config.poll_interval_seconds)

        # --- Final result ---
        run_result    = self._cloudtest.get_run_result(run_id)
        window_end    = datetime.now(timezone.utc)
        slo_passed    = run_result.passed_slo() if run_result else False
        duration_min  = run_result.duration_minutes if run_result else 0.0

        report = LoadTestReport(
            run_id=run_id,
            monitor_id=monitor_id,
            window_start=window_start,
            window_end=window_end,
            series=all_series,
            anomalies=all_anomalies,
        )

        # --- Confluence report ---
        self._state = OrchestratorState.COMPLETING
        confluence_page = self._confluence.publish_load_test_report(
            space_key=self._config.space_key,
            parent_id=self._config.parent_page_id,
            run_id=run_id,
            composition_name=run_request.composition_name,
            duration_minutes=duration_min,
            slo_passed=slo_passed,
            report=report,
            target_vus=run_request.ramp.target_vus,
            ramp_minutes=run_request.ramp.ramp_duration_minutes,
            hold_minutes=run_request.ramp.hold_duration_minutes,
            region=run_request.region or "",
        )

        # --- Teams: run complete card ---
        critical_count = sum(1 for a in all_anomalies if a.severity.value == "CRITICAL")
        self._teams.post_run_complete(
            channel_id=channel_id,
            run_id=run_id,
            composition_name=run_request.composition_name,
            duration_minutes=duration_min,
            slo_passed=slo_passed,
            anomaly_count=len(all_anomalies),
            critical_count=critical_count,
            report_url=confluence_page.url,
        )

        # --- Cleanup: Datadog monitor ---
        self._datadog.delete_monitor(monitor_id)

        # --- Teardown grid ---
        self._cloudtest.deprovision_grid(grid_id)
        self._cloudtest.wait_for_grid(
            grid_id,
            GridStatus.STOPPED,
            poll_interval_seconds=max(1, int(self._config.poll_interval_seconds)),
            timeout_minutes=10,
        )
        log.info(
            "ALTO: session complete — run %s, grid %s stopped, SLO %s",
            run_id, grid_id, "PASSED" if slo_passed else "FAILED",
        )

        self._state = OrchestratorState.DONE
        return SessionResult(
            state=OrchestratorState.DONE,
            run_id=run_id,
            grid_id=grid_id,
            slo_passed=slo_passed,
            anomaly_count=len(all_anomalies),
            jira_issues=jira_issues,
            confluence_page_url=confluence_page.url,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)
