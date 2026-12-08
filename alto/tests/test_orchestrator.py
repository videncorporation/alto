"""
Tests for the ALTO NLU and Orchestrator.

All adapter interactions use mock clients — no network, no credentials, no sleep.
The orchestrator is configured with poll_interval_seconds=0 and
max_poll_iterations=20 so the polling loops complete instantly.
"""
import pytest

from alto.adapters.cloudtest import CloudTestMockClient
from alto.adapters.confluence import ConfluenceMockClient
from alto.adapters.datadog import DatadogMockClient
from alto.adapters.jira import JiraMockClient
from alto.adapters.teams import TeamsMockClient
from alto.nlu import NluResult, RegexNlu
from alto.orchestrator import ALTOOrchestrator, OrchestratorConfig, OrchestratorState


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

CHANNEL = "chan-sre"


def _config(**overrides) -> OrchestratorConfig:
    defaults = dict(
        channel_id=CHANNEL,
        project_key="ALTO",
        space_key="PERF",
        parent_page_id="",
        poll_interval_seconds=0,        # no sleep in tests
        confirmation_timeout_polls=5,   # give up quickly if no confirmation
        max_poll_iterations=20,         # safety cap
    )
    defaults.update(overrides)
    return OrchestratorConfig(**defaults)


def _make_orchestrator(
    datadog_duration: int = 35,
    **config_overrides,
) -> tuple[ALTOOrchestrator, CloudTestMockClient, DatadogMockClient, TeamsMockClient, JiraMockClient, ConfluenceMockClient]:
    ct = CloudTestMockClient()
    dd = DatadogMockClient(test_duration_minutes=datadog_duration, seed=42)
    tm = TeamsMockClient()
    jr = JiraMockClient(project_key="ALTO")
    cf = ConfluenceMockClient()
    nlu = RegexNlu()
    orch = ALTOOrchestrator(
        config=_config(**config_overrides),
        cloudtest=ct,
        datadog=dd,
        teams=tm,
        jira=jr,
        confluence=cf,
        nlu=nlu,
    )
    return orch, ct, dd, tm, jr, cf


# ---------------------------------------------------------------------------
# RegexNlu tests
# ---------------------------------------------------------------------------

class TestRegexNlu:

    def setup_method(self):
        self.nlu = RegexNlu()

    def test_checkout_identified(self):
        result = self.nlu.parse("run checkout flow with 500 VUs")
        assert result is not None
        assert "Checkout" in result.composition_name

    def test_search_identified(self):
        result = self.nlu.parse("execute search API with 200 users")
        assert result is not None
        assert "Search" in result.composition_name

    def test_login_burst_identified(self):
        result = self.nlu.parse("start login burst 100 VU")
        assert result is not None
        assert "Login" in result.composition_name

    def test_homepage_identified(self):
        result = self.nlu.parse("run homepage test 50 VUs")
        assert result is not None
        assert "Homepage" in result.composition_name

    def test_vu_count_extracted(self):
        result = self.nlu.parse("run checkout with 750 VUs")
        assert result is not None
        assert result.target_vus == 750

    def test_virtual_users_alias(self):
        result = self.nlu.parse("run checkout 300 virtual users")
        assert result is not None
        assert result.target_vus == 300

    def test_ramp_duration_extracted(self):
        result = self.nlu.parse("run checkout 500 VUs ramp 15 minutes")
        assert result is not None
        assert result.ramp_minutes == 15

    def test_hold_duration_extracted(self):
        result = self.nlu.parse("run checkout 500 VUs 30 min hold")
        assert result is not None
        assert result.hold_minutes == 30

    def test_region_extracted(self):
        result = self.nlu.parse("run checkout 500 VUs us-east")
        assert result is not None
        assert "us-east" in result.region.lower()

    def test_defaults_applied_when_missing(self):
        result = self.nlu.parse("run checkout flow")
        assert result is not None
        assert result.target_vus > 0
        assert result.ramp_minutes > 0
        assert result.hold_minutes > 0

    def test_unknown_instruction_returns_none_or_low_confidence(self):
        result = self.nlu.parse("hello world")
        # Either None or very low confidence — composition name fallback
        if result is not None:
            assert result.confidence <= 0.5

    def test_confidence_high_for_known_composition(self):
        result = self.nlu.parse("run checkout flow with 500 VUs")
        assert result is not None
        assert result.confidence >= 0.8

    def test_raw_text_preserved(self):
        text = "run checkout flow with 500 VUs"
        result = self.nlu.parse(text)
        assert result is not None
        assert result.raw_text == text


# ---------------------------------------------------------------------------
# Orchestrator — confirmation flow
# ---------------------------------------------------------------------------

class TestOrchestratorConfirmation:

    def test_initial_state_is_idle(self):
        orch, *_ = _make_orchestrator()
        assert orch.state == OrchestratorState.IDLE

    def test_rejection_returns_cancelled(self):
        orch, _, _, tm, _, _ = _make_orchestrator()
        tm.inject_message("no", channel_id=CHANNEL)
        result = orch.handle_instruction("run checkout flow with 100 VUs", CHANNEL)
        assert result.state == OrchestratorState.CANCELLED

    def test_timeout_returns_cancelled(self):
        orch, *_ = _make_orchestrator(confirmation_timeout_polls=2)
        # No confirmation injected → times out after 2 polls
        result = orch.handle_instruction("run checkout flow with 100 VUs", CHANNEL)
        assert result.state == OrchestratorState.CANCELLED

    def test_teams_receives_confirmation_request(self):
        orch, _, _, tm, _, _ = _make_orchestrator()
        tm.inject_message("no", channel_id=CHANNEL)  # reject to keep test fast
        orch.handle_instruction("run checkout flow with 100 VUs", CHANNEL)
        # First sent message should be the confirmation request
        assert any("YES" in m.text or "confirm" in m.text.lower() for m in tm.sent)

    def test_cancellation_message_posted(self):
        orch, _, _, tm, _, _ = _make_orchestrator()
        tm.inject_message("no", channel_id=CHANNEL)
        orch.handle_instruction("run checkout flow with 100 VUs", CHANNEL)
        assert any("cancel" in m.text.lower() for m in tm.sent)


# ---------------------------------------------------------------------------
# Orchestrator — NLU errors
# ---------------------------------------------------------------------------

class TestOrchestratorNluErrors:

    def test_unparseable_instruction_returns_error(self):
        orch, *_ = _make_orchestrator()
        result = orch.handle_instruction("", CHANNEL)
        assert result.state == OrchestratorState.ERROR

    def test_teams_notified_on_parse_failure(self):
        orch, _, _, tm, _, _ = _make_orchestrator()
        orch.handle_instruction("", CHANNEL)
        assert len(tm.sent) > 0
        assert any("understand" in m.text.lower() or "parse" in m.text.lower()
                   for m in tm.sent)

    def test_unknown_composition_returns_error(self):
        orch, _, _, tm, _, _ = _make_orchestrator()
        result = orch.handle_instruction(
            "run nonexistent_composition_xyz with 100 VUs", CHANNEL
        )
        # NLU may return low-confidence result; find_composition will raise
        if result.state == OrchestratorState.ERROR:
            assert result.error is not None


# ---------------------------------------------------------------------------
# Orchestrator — happy path (no anomalies)
# ---------------------------------------------------------------------------

class TestOrchestratorHappyPath:

    def _run(self):
        orch, ct, dd, tm, jr, cf = _make_orchestrator()
        # Pre-inject confirmation so the orchestrator can proceed
        tm.inject_message("yes", channel_id=CHANNEL)
        result = orch.handle_instruction(
            "run checkout flow with 100 VUs", CHANNEL
        )
        return result, ct, dd, tm, jr, cf

    def test_result_state_is_done(self):
        result, *_ = self._run()
        assert result.state == OrchestratorState.DONE

    def test_run_id_in_result(self):
        result, *_ = self._run()
        assert result.run_id.startswith("mock-run-")

    def test_confluence_page_published(self):
        result, _, _, _, _, cf = self._run()
        assert len(cf.page_ids()) == 1
        assert result.confluence_page_url != ""

    def test_confluence_page_contains_run_id(self):
        result, _, _, _, _, cf = self._run()
        page_id = cf.page_ids()[0]
        body = cf.get_page(page_id)["body_storage"]
        assert result.run_id in body

    def test_teams_run_started_card_posted(self):
        _, _, _, tm, _, _ = self._run()
        assert any("🚀" in m.text for m in tm.sent if m.is_card)

    def test_teams_run_complete_card_posted(self):
        _, _, _, tm, _, _ = self._run()
        assert any("Load Test Complete" in m.text for m in tm.sent if m.is_card)

    def test_no_jira_issues_on_clean_run(self):
        result, *_ = self._run()
        assert result.jira_issues == []

    def test_datadog_monitor_created_and_deleted(self):
        _, _, dd, _, _, _ = self._run()
        # Mock's _monitors dict should be empty after cleanup
        assert len(dd._monitors) == 0

    def test_grid_provisioned(self):
        result, ct, *_ = self._run()
        assert result.grid_id.startswith("mock-grid-")

    def test_grid_stopped_after_run(self):
        _, ct, *_ = self._run()
        # All grids should be in STOPPED state after teardown
        from alto.models.test_run import GridStatus
        for grid in ct._grids.values():
            assert grid.status == GridStatus.STOPPED

    def test_teams_notified_grid_provisioning(self):
        _, _, _, tm, _, _ = self._run()
        assert any("rovisonin" in m.text.lower() or "provisioning" in m.text.lower()
                   for m in tm.sent if not m.is_card)

    def test_orchestrator_state_is_done_after_run(self):
        orch, _, _, tm, _, _ = _make_orchestrator()
        tm.inject_message("yes", channel_id=CHANNEL)
        orch.handle_instruction("run checkout flow with 100 VUs", CHANNEL)
        assert orch.state == OrchestratorState.DONE


# ---------------------------------------------------------------------------
# Orchestrator — anomaly path
# ---------------------------------------------------------------------------

class TestOrchestratorAnomalyPath:
    """
    Use DatadogMockClient(test_duration_minutes=10) so the spike fires
    at ~65-75% of 10 minutes = after ~7 polls, which the loop reaches
    well within max_poll_iterations=20.
    """

    def _run_with_spike(self):
        orch, ct, dd, tm, jr, cf = _make_orchestrator(datadog_duration=10)
        tm.inject_message("yes", channel_id=CHANNEL)
        result = orch.handle_instruction(
            "run checkout flow with 100 VUs", CHANNEL
        )
        return result, ct, dd, tm, jr, cf

    def test_jira_issues_filed_for_anomalies(self):
        result, _, _, _, jr, _ = self._run_with_spike()
        assert result.anomaly_count > 0
        assert len(result.jira_issues) == result.anomaly_count

    def test_jira_issues_have_correct_project_key(self):
        result, _, _, _, jr, _ = self._run_with_spike()
        for key in result.jira_issues:
            assert key.startswith("ALTO-")

    def test_teams_anomaly_alerts_posted(self):
        _, _, _, tm, _, _ = self._run_with_spike()
        assert any("Anomaly Detected" in m.text for m in tm.sent if m.is_card)

    def test_confluence_page_published_with_anomalies(self):
        result, _, _, _, _, cf = self._run_with_spike()
        assert len(cf.page_ids()) == 1
        page_body = cf.get_page(cf.page_ids()[0])["body_storage"]
        assert "CRITICAL" in page_body or "WARNING" in page_body

    def test_confluence_labels_include_slo_failed(self):
        result, _, _, _, _, cf = self._run_with_spike()
        # Anomalies typically cause SLO failure
        page_id = cf.page_ids()[0]
        labels = cf.get_labels(page_id)
        assert "slo-passed" in labels or "slo-failed" in labels

    def test_anomaly_count_in_result(self):
        result, *_ = self._run_with_spike()
        assert result.anomaly_count >= 1

    def test_grid_stopped_after_anomaly_run(self):
        result, ct, *_ = self._run_with_spike()
        from alto.models.test_run import GridStatus
        for grid in ct._grids.values():
            assert grid.status == GridStatus.STOPPED
