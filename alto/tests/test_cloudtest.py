"""
Tests for the CloudTest adapter.

All tests run against CloudTestMockClient — no network, no credentials required.
The same tests are designed to work against CloudTestClient when real
credentials are available: set CLOUDTEST_BASE_URL and CLOUDTEST_API_KEY env vars.
"""
import os
from datetime import datetime, timezone

import pytest

from alto.adapters.cloudtest import (
    CloudTestMockClient,
    CloudTestNotFoundError,
)
from alto.models.test_run import RampProfile, RunRequest, RunResult, RunStatus


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_client():
    base_url = os.environ.get("CLOUDTEST_BASE_URL")
    api_key = os.environ.get("CLOUDTEST_API_KEY")
    if base_url and api_key:
        from alto.adapters.cloudtest import CloudTestClient
        return CloudTestClient(base_url=base_url, api_key=api_key)
    return CloudTestMockClient()


@pytest.fixture
def client():
    return _make_client()


@pytest.fixture
def checkout_request() -> RunRequest:
    return RunRequest(
        composition_id="comp-001",
        composition_name="Checkout Flow",
        ramp=RampProfile(target_vus=500, ramp_duration_minutes=2, hold_duration_minutes=5),
        region="us-east-1",
    )


# ---------------------------------------------------------------------------
# Composition listing
# ---------------------------------------------------------------------------

class TestListCompositions:

    def test_returns_list(self, client):
        comps = client.list_compositions()
        assert len(comps) > 0

    def test_all_have_id_and_name(self, client):
        for comp in client.list_compositions():
            assert comp.id
            assert comp.name

    def test_find_by_name_exact(self, client):
        comp = client.find_composition("Checkout Flow")
        assert comp.id == "comp-001"

    def test_find_by_name_case_insensitive(self, client):
        comp = client.find_composition("checkout flow")
        assert comp.id == "comp-001"

    def test_find_missing_raises(self, client):
        with pytest.raises(CloudTestNotFoundError):
            client.find_composition("does-not-exist")


# ---------------------------------------------------------------------------
# Starting a run
# ---------------------------------------------------------------------------

class TestStartRun:

    def test_returns_run_id(self, client, checkout_request):
        run_id = client.start_run(checkout_request)
        assert run_id

    def test_initial_status_is_starting_or_running(self, client, checkout_request):
        run_id = client.start_run(checkout_request)
        status = client.get_run_status(run_id)
        assert status in (RunStatus.STARTING, RunStatus.RUNNING)

    def test_two_runs_have_different_ids(self, client, checkout_request):
        id1 = client.start_run(checkout_request)
        id2 = client.start_run(checkout_request)
        assert id1 != id2


# ---------------------------------------------------------------------------
# Run lifecycle
# ---------------------------------------------------------------------------

class TestRunLifecycle:

    def test_reaches_running(self, client, checkout_request):
        run_id = client.start_run(checkout_request)
        status = RunStatus.STARTING
        for _ in range(5):
            status = client.get_run_status(run_id)
            if status == RunStatus.RUNNING:
                break
        assert status == RunStatus.RUNNING

    def test_reaches_completed(self, client, checkout_request):
        run_id = client.start_run(checkout_request)
        status = RunStatus.STARTING
        for _ in range(20):
            status = client.get_run_status(run_id)
            if status.is_terminal:
                break
        assert status == RunStatus.COMPLETED

    def test_abort_sets_status(self, client, checkout_request):
        run_id = client.start_run(checkout_request)
        client.get_run_status(run_id)
        client.get_run_status(run_id)
        client.stop_run(run_id)
        assert client.get_run_status(run_id) == RunStatus.ABORTED

    def test_aborted_is_terminal(self):
        assert RunStatus.ABORTED.is_terminal

    def test_running_is_not_terminal(self):
        assert not RunStatus.RUNNING.is_terminal


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class TestRunMetrics:

    def test_metrics_have_all_fields(self, client, checkout_request):
        run_id = client.start_run(checkout_request)
        for _ in range(5):
            client.get_run_status(run_id)
        metrics = client.get_run_metrics(run_id)
        assert metrics.active_vus >= 0
        assert metrics.throughput_rpm >= 0
        assert metrics.p50_ms > 0
        assert metrics.p99_ms > 0
        assert 0.0 <= metrics.error_rate <= 1.0

    def test_vus_ramp_up_gradually(self, client):
        ramp = RampProfile(target_vus=500, ramp_duration_minutes=10, hold_duration_minutes=20)
        req = RunRequest(
            composition_id="comp-001",
            composition_name="Checkout Flow",
            ramp=ramp,
            region="us-east-1",
        )
        run_id = client.start_run(req)
        metrics = client.get_run_metrics(run_id)
        assert metrics.active_vus < ramp.target_vus

    def test_anomaly_flag_on_spike(self, client, checkout_request):
        run_id = client.start_run(checkout_request)
        for _ in range(20):
            client.get_run_status(run_id)
        metrics = client.get_run_metrics(run_id)
        if metrics.p99_ms > 1000:
            assert metrics.is_anomalous(p99_threshold_ms=1000)
        else:
            assert not metrics.is_anomalous(p99_threshold_ms=1000)

    def test_anomaly_summary_string(self, client, checkout_request):
        run_id = client.start_run(checkout_request)
        metrics = client.get_run_metrics(run_id)
        summary = metrics.summary()
        assert "VUs" in summary
        assert "req/min" in summary
        assert "p99=" in summary


# ---------------------------------------------------------------------------
# Final result
# ---------------------------------------------------------------------------

class TestRunResult:

    def test_result_after_completion(self, client, checkout_request):
        run_id = client.start_run(checkout_request)
        for _ in range(20):
            status = client.get_run_status(run_id)
            if status.is_terminal:
                break
        result = client.get_run_result(run_id)
        assert result.run_id == run_id
        assert result.status == RunStatus.COMPLETED
        assert result.peak_vus == checkout_request.ramp.target_vus
        assert result.duration_minutes > 0

    def test_slo_pass_on_clean_run(self):
        result = RunResult(
            run_id="x",
            composition_id="c",
            composition_name="Test",
            status=RunStatus.COMPLETED,
            region="us-east-1",
            started_at=datetime(2026, 12, 6, 9, 0, tzinfo=timezone.utc),
            ended_at=datetime(2026, 12, 6, 9, 40, tzinfo=timezone.utc),
            peak_vus=500,
            avg_throughput_rpm=2800,
            avg_p50_ms=142,
            avg_p95_ms=260,
            avg_p99_ms=380,
            overall_error_rate=0.001,
        )
        assert result.passed_slo()

    def test_slo_fail_on_high_p99(self):
        result = RunResult(
            run_id="x",
            composition_id="c",
            composition_name="Test",
            status=RunStatus.COMPLETED,
            region="us-east-1",
            started_at=datetime(2026, 12, 6, 9, 0, tzinfo=timezone.utc),
            ended_at=datetime(2026, 12, 6, 9, 40, tzinfo=timezone.utc),
            peak_vus=500,
            avg_throughput_rpm=2800,
            avg_p50_ms=142,
            avg_p95_ms=260,
            avg_p99_ms=1840,
            overall_error_rate=0.001,
        )
        assert not result.passed_slo()


# ---------------------------------------------------------------------------
# RampProfile helpers
# ---------------------------------------------------------------------------

class TestRampProfile:

    def test_total_duration(self):
        ramp = RampProfile(target_vus=500, ramp_duration_minutes=10, hold_duration_minutes=30)
        assert ramp.total_duration_minutes == 40

    def test_vus_per_minute(self):
        ramp = RampProfile(target_vus=500, ramp_duration_minutes=10, hold_duration_minutes=30)
        assert ramp.vus_per_minute() == 50.0

    def test_instant_ramp(self):
        ramp = RampProfile(target_vus=200, ramp_duration_minutes=0, hold_duration_minutes=15)
        assert ramp.vus_per_minute() == 200.0
