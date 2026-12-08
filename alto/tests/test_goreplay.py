"""
Tests for the GoReplay NLU parser, mock adapter, and orchestrator GoReplay path.

All tests are offline — no network, no GoReplay binary required.
The orchestrator is configured with poll_interval_seconds=0 and
max_poll_iterations=20 so the polling loops complete instantly.
"""
import pytest

from alto.adapters.cloudtest import CloudTestMockClient
from alto.adapters.confluence import ConfluenceMockClient
from alto.adapters.datadog import DatadogMockClient
from alto.adapters.goreplay import GoReplayMockClient, GoReplayNotFoundError
from alto.adapters.jira import JiraMockClient
from alto.adapters.teams import TeamsMockClient
from alto.models.goreplay import GoReplayMode, GoReplayRequest, GoReplayStatus
from alto.nlu import GoReplayNlu, is_goreplay_instruction
from alto.orchestrator import ALTOOrchestrator, OrchestratorConfig, OrchestratorState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

CHANNEL = "chan-sre"


def _config(**overrides) -> OrchestratorConfig:
    defaults = dict(
        channel_id=CHANNEL,
        project_key="ALTO",
        space_key="PERF",
        parent_page_id="",
        poll_interval_seconds=0,
        confirmation_timeout_polls=5,
        max_poll_iterations=20,
    )
    defaults.update(overrides)
    return OrchestratorConfig(**defaults)


def _make_orchestrator(datadog_duration: int = 1000) -> tuple[
    ALTOOrchestrator,
    CloudTestMockClient,
    DatadogMockClient,
    TeamsMockClient,
    JiraMockClient,
    ConfluenceMockClient,
    GoReplayMockClient,
]:
    ct  = CloudTestMockClient()
    dd  = DatadogMockClient(test_duration_minutes=datadog_duration, seed=42)
    tm  = TeamsMockClient()
    jr  = JiraMockClient(project_key="ALTO")
    cf  = ConfluenceMockClient()
    gor = GoReplayMockClient()
    orch = ALTOOrchestrator(
        config=_config(),
        cloudtest=ct,
        datadog=dd,
        teams=tm,
        jira=jr,
        confluence=cf,
        goreplay=gor,
    )
    return orch, ct, dd, tm, jr, cf, gor


# ---------------------------------------------------------------------------
# GoReplay NLU
# ---------------------------------------------------------------------------

class TestGoReplayNlu:

    def setup_method(self):
        self.nlu = GoReplayNlu()

    def test_replay_mode_detected(self):
        result = self.nlu.parse("replay checkout traffic at 2x speed for 30 minutes")
        assert result is not None
        assert result.request.mode == GoReplayMode.REPLAY

    def test_mirror_mode_detected(self):
        result = self.nlu.parse("mirror production traffic to http://staging.internal for 20 minutes")
        assert result is not None
        assert result.request.mode == GoReplayMode.MIRROR

    def test_capture_mode_detected(self):
        result = self.nlu.parse("capture login traffic on port 443 for 15 minutes")
        assert result is not None
        assert result.request.mode == GoReplayMode.CAPTURE

    def test_replay_speed_extracted(self):
        result = self.nlu.parse("replay checkout at 2x speed for 30 minutes")
        assert result is not None
        assert result.request.replay_speed == 2.0

    def test_replay_speed_float(self):
        result = self.nlu.parse("replay checkout at 1.5x speed for 30 minutes")
        assert result is not None
        assert result.request.replay_speed == 1.5

    def test_duration_extracted(self):
        result = self.nlu.parse("replay checkout traffic for 45 minutes")
        assert result is not None
        assert result.request.duration_minutes == 45

    def test_target_host_extracted(self):
        result = self.nlu.parse("mirror traffic to http://staging.internal for 20 minutes")
        assert result is not None
        assert "staging.internal" in result.request.target_host

    def test_port_extracted(self):
        result = self.nlu.parse("capture traffic on port 443 for 10 minutes")
        assert result is not None
        assert result.request.source_port == 443

    def test_url_filter_from_checkout_hint(self):
        result = self.nlu.parse("replay checkout traffic for 30 minutes")
        assert result is not None
        assert result.request.http_allow_url != ""
        assert "checkout" in result.request.http_allow_url

    def test_input_file_extracted(self):
        result = self.nlu.parse("replay from file traffic.gor for 10 minutes")
        assert result is not None
        assert result.request.input_file == "traffic.gor"

    def test_non_goreplay_instruction_returns_none(self):
        result = self.nlu.parse("run checkout flow with 500 VUs")
        assert result is None

    def test_confidence_lower_without_target(self):
        result = self.nlu.parse("replay checkout traffic for 30 minutes")
        assert result is not None
        # No target host → lower confidence
        assert result.request.target_host == ""
        assert result.confidence < 1.0

    def test_raw_text_preserved(self):
        text = "replay checkout traffic at 2x speed for 30 minutes"
        result = self.nlu.parse(text)
        assert result is not None
        assert result.raw_text == text

    def test_is_goreplay_instruction_true(self):
        assert is_goreplay_instruction("replay checkout traffic at 2x speed")
        assert is_goreplay_instruction("mirror production to staging")
        assert is_goreplay_instruction("capture login traffic")
        assert is_goreplay_instruction("goreplay playback")

    def test_is_goreplay_instruction_false(self):
        assert not is_goreplay_instruction("run checkout flow with 500 VUs")
        assert not is_goreplay_instruction("start login burst 100 VU")


# ---------------------------------------------------------------------------
# GoReplayMockClient
# ---------------------------------------------------------------------------

class TestGoReplayMockClient:

    def _req(self, mode=GoReplayMode.REPLAY, duration=5):
        return GoReplayRequest(
            mode=mode,
            target_host="http://staging.internal",
            replay_speed=1.0,
            duration_minutes=duration,
        )

    def test_start_session_returns_id(self):
        client = GoReplayMockClient()
        sid = client.start_session(self._req())
        assert sid.startswith("mock-gor-")

    def test_sequential_session_ids(self):
        client = GoReplayMockClient()
        s1 = client.start_session(self._req())
        s2 = client.start_session(self._req())
        assert s1 != s2

    def test_initial_status_is_starting(self):
        client = GoReplayMockClient()
        sid = client.start_session(self._req(duration=100))
        # get_session_status advances, so check via internal state
        assert client._sessions[sid].status == GoReplayStatus.STARTING

    def test_advances_to_running(self):
        client = GoReplayMockClient()
        sid = client.start_session(self._req(duration=100))
        # Need 2 get_session_status calls to reach RUNNING
        client.get_session_status(sid)
        client.get_session_status(sid)
        assert client.get_session_status(sid) == GoReplayStatus.RUNNING

    def test_completes_after_duration_ticks(self):
        client = GoReplayMockClient()
        sid = client.start_session(self._req(duration=3))
        for _ in range(10):
            status = client.get_session_status(sid)
            if status.is_terminal:
                break
        assert status == GoReplayStatus.COMPLETED

    def test_stop_session_sets_stopped(self):
        client = GoReplayMockClient()
        sid = client.start_session(self._req(duration=100))
        client.stop_session(sid)
        assert client._sessions[sid].status == GoReplayStatus.STOPPED

    def test_get_session_returns_stats(self):
        client = GoReplayMockClient()
        sid = client.start_session(self._req(duration=100))
        # Advance to RUNNING
        client.get_session_status(sid)
        client.get_session_status(sid)
        session = client.get_session(sid)
        assert session.session_id == sid
        assert session.stats is not None

    def test_unknown_session_raises(self):
        client = GoReplayMockClient()
        with pytest.raises(GoReplayNotFoundError):
            client.get_session_status("nonexistent")

    def test_wait_for_status_reaches_running(self):
        client = GoReplayMockClient()
        sid = client.start_session(self._req(duration=100))
        status = client.wait_for_status(
            sid, GoReplayStatus.RUNNING, poll_interval_seconds=0, timeout_minutes=1
        )
        assert status == GoReplayStatus.RUNNING


# ---------------------------------------------------------------------------
# Orchestrator — GoReplay path
# ---------------------------------------------------------------------------

class TestOrchestratorGoReplayHappyPath:

    def _run(self):
        orch, ct, dd, tm, jr, cf, gor = _make_orchestrator()
        tm.inject_message("yes", channel_id=CHANNEL)
        result = orch.handle_instruction(
            "replay checkout traffic at 1x speed for 30 minutes to http://staging.internal",
            CHANNEL,
        )
        return result, ct, dd, tm, jr, cf, gor

    def test_state_is_done(self):
        result, *_ = self._run()
        assert result.state == OrchestratorState.DONE

    def test_goreplay_session_id_in_result(self):
        result, *_ = self._run()
        assert result.goreplay_session_id.startswith("mock-gor-")

    def test_no_jira_issues_on_clean_replay(self):
        result, *_ = self._run()
        assert result.jira_issues == []

    def test_confluence_report_published(self):
        result, _, _, _, _, cf, _ = self._run()
        assert len(cf.page_ids()) == 1
        assert result.confluence_page_url != ""

    def test_confluence_body_contains_session_id(self):
        result, _, _, _, _, cf, _ = self._run()
        body = cf.get_page(cf.page_ids()[0])["body_storage"]
        assert result.goreplay_session_id in body

    def test_teams_run_complete_card_posted(self):
        _, _, _, tm, _, _, _ = self._run()
        assert any("Load Test Complete" in m.text for m in tm.sent if m.is_card)

    def test_teams_notified_session_started(self):
        _, _, _, tm, _, _, _ = self._run()
        assert any("GoReplay" in m.text for m in tm.sent if not m.is_card)

    def test_datadog_monitor_cleaned_up(self):
        _, _, dd, _, _, _, _ = self._run()
        assert len(dd._monitors) == 0

    def test_cloudtest_not_called(self):
        _, ct, *_ = self._run()
        # No CloudTest runs should be created for GoReplay sessions
        assert len(ct._runs) == 0


class TestOrchestratorGoReplayConfirmation:

    def test_rejection_returns_cancelled(self):
        orch, _, _, tm, _, _, _ = _make_orchestrator()
        tm.inject_message("no", channel_id=CHANNEL)
        result = orch.handle_instruction(
            "replay checkout traffic for 30 minutes to http://staging.internal",
            CHANNEL,
        )
        assert result.state == OrchestratorState.CANCELLED

    def test_teams_notified_on_cancellation(self):
        orch, _, _, tm, _, _, _ = _make_orchestrator()
        tm.inject_message("no", channel_id=CHANNEL)
        orch.handle_instruction(
            "replay checkout traffic for 30 minutes to http://staging.internal",
            CHANNEL,
        )
        assert any("cancel" in m.text.lower() for m in tm.sent)

    def test_no_goreplay_adapter_returns_error(self):
        from alto.nlu import RegexNlu
        orch = ALTOOrchestrator(
            config=_config(),
            cloudtest=CloudTestMockClient(),
            datadog=DatadogMockClient(),
            teams=TeamsMockClient(),
            jira=JiraMockClient(),
            confluence=ConfluenceMockClient(),
            goreplay=None,   # deliberately not wired
        )
        result = orch.handle_instruction(
            "replay checkout traffic for 30 minutes",
            CHANNEL,
        )
        assert result.state == OrchestratorState.ERROR
        assert "GoReplay" in (result.error or "")


class TestOrchestratorGoReplayAnomalyPath:
    """
    Use DatadogMockClient(test_duration_minutes=10) so the spike fires
    around poll 7, well within max_poll_iterations=20.
    """

    def _run_with_spike(self):
        orch, ct, dd, tm, jr, cf, gor = _make_orchestrator(datadog_duration=10)
        tm.inject_message("yes", channel_id=CHANNEL)
        result = orch.handle_instruction(
            "replay checkout traffic at 2x speed for 30 minutes to http://staging.internal",
            CHANNEL,
        )
        return result, ct, dd, tm, jr, cf, gor

    def test_jira_issues_filed_for_anomalies(self):
        result, _, _, _, jr, _, _ = self._run_with_spike()
        assert result.anomaly_count > 0
        assert len(result.jira_issues) == result.anomaly_count

    def test_teams_anomaly_alert_posted(self):
        _, _, _, tm, _, _, _ = self._run_with_spike()
        assert any("Anomaly Detected" in m.text for m in tm.sent if m.is_card)

    def test_confluence_page_shows_anomaly_severity(self):
        result, _, _, _, _, cf, _ = self._run_with_spike()
        body = cf.get_page(cf.page_ids()[0])["body_storage"]
        assert "CRITICAL" in body or "WARNING" in body

    def test_slo_failed_on_anomalies(self):
        result, *_ = self._run_with_spike()
        assert not result.slo_passed
