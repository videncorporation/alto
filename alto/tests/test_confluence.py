"""
Tests for the Confluence adapter.

All tests run against ConfluenceMockClient — no network, no credentials required.
"""
from datetime import datetime, timezone

import pytest

from alto.adapters.confluence import ConfluenceMockClient, ConfluenceNotFoundError
from alto.models.confluence import (
    CreatedPage,
    PageRequest,
    PageStatus,
    UpdatedPage,
    build_report_page_storage,
)
from alto.models.datadog import AnomalyEvent, LoadTestReport, MetricPoint, MetricSeries, Severity


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def client() -> ConfluenceMockClient:
    return ConfluenceMockClient()


def _request(title: str = "Test Report", space: str = "PERF") -> PageRequest:
    return PageRequest(
        title=title,
        space_key=space,
        body_storage="<p>content</p>",
        labels=["alto", "load-test"],
    )


def _empty_report() -> LoadTestReport:
    return LoadTestReport(
        run_id="run-001",
        monitor_id="mon-001",
        window_start=datetime(2026, 12, 6, 9, 0, tzinfo=timezone.utc),
        window_end=datetime(2026, 12, 6, 9, 35, tzinfo=timezone.utc),
    )


def _anomaly(severity: Severity = Severity.CRITICAL, snapshot_url: str = "") -> AnomalyEvent:
    return AnomalyEvent(
        timestamp=datetime.now(timezone.utc),
        metric_name="p99 latency",
        current_value=1840.0,
        threshold_value=1000.0,
        severity=severity,
        unit="ms",
        snapshot_url=snapshot_url,
    )


def _series(name: str = "p99 latency", value: float = 350.0) -> MetricSeries:
    return MetricSeries(
        name=name,
        dd_query="avg:...",
        points=[MetricPoint(timestamp=datetime.now(timezone.utc), value=value)],
        unit="ms",
    )


# ---------------------------------------------------------------------------
# create_page
# ---------------------------------------------------------------------------

class TestCreatePage:

    def test_returns_created_page(self, client):
        page = client.create_page(_request())
        assert isinstance(page, CreatedPage)

    def test_id_starts_with_mock_page(self, client):
        page = client.create_page(_request())
        assert page.id.startswith("mock-page-")

    def test_sequential_ids(self, client):
        p1 = client.create_page(_request("R1"))
        p2 = client.create_page(_request("R2"))
        assert p1.id != p2.id

    def test_title_stored(self, client):
        page = client.create_page(_request("My Report"))
        assert client.get_page(page.id)["title"] == "My Report"

    def test_space_key_stored(self, client):
        page = client.create_page(_request(space="LOAD"))
        assert client.get_page(page.id)["space_key"] == "LOAD"

    def test_body_stored(self, client):
        req = PageRequest("T", "S", body_storage="<h1>Hello</h1>")
        page = client.create_page(req)
        assert "<h1>Hello</h1>" in client.get_page(page.id)["body_storage"]

    def test_labels_stored_on_create(self, client):
        page = client.create_page(_request())
        assert "alto" in client.get_labels(page.id)
        assert "load-test" in client.get_labels(page.id)

    def test_url_contains_page_id(self, client):
        page = client.create_page(_request())
        assert page.id in page.url

    def test_version_starts_at_1(self, client):
        page = client.create_page(_request())
        assert page.version == 1

    def test_page_id_in_page_ids(self, client):
        page = client.create_page(_request())
        assert page.id in client.page_ids()


# ---------------------------------------------------------------------------
# update_page
# ---------------------------------------------------------------------------

class TestUpdatePage:

    def test_returns_updated_page(self, client):
        page = client.create_page(_request())
        result = client.update_page(page.id, "New Title", "<p>new</p>", 2)
        assert isinstance(result, UpdatedPage)

    def test_title_updated(self, client):
        page = client.create_page(_request("Old"))
        client.update_page(page.id, "New", "<p>x</p>", 2)
        assert client.get_page(page.id)["title"] == "New"

    def test_body_updated(self, client):
        page = client.create_page(_request())
        client.update_page(page.id, "T", "<p>updated body</p>", 2)
        assert "updated body" in client.get_page(page.id)["body_storage"]

    def test_version_updated(self, client):
        page = client.create_page(_request())
        client.update_page(page.id, "T", "<p>x</p>", 2)
        assert client.get_page(page.id)["version"] == 2

    def test_update_missing_page_raises(self, client):
        with pytest.raises(ConfluenceNotFoundError):
            client.update_page("nonexistent", "T", "<p>x</p>", 2)


# ---------------------------------------------------------------------------
# get_page
# ---------------------------------------------------------------------------

class TestGetPage:

    def test_get_existing_page(self, client):
        page = client.create_page(_request())
        data = client.get_page(page.id)
        assert data["id"] == page.id

    def test_get_missing_page_raises(self, client):
        with pytest.raises(ConfluenceNotFoundError):
            client.get_page("nonexistent")


# ---------------------------------------------------------------------------
# add_labels
# ---------------------------------------------------------------------------

class TestAddLabels:

    def test_adds_labels(self, client):
        page = client.create_page(_request())
        client.add_labels(page.id, ["env:prod", "team:resiliency"])
        labels = client.get_labels(page.id)
        assert "env:prod" in labels
        assert "team:resiliency" in labels

    def test_no_duplicate_labels(self, client):
        page = client.create_page(_request())
        client.add_labels(page.id, ["alto"])   # already on page from create
        assert client.get_labels(page.id).count("alto") == 1

    def test_add_labels_to_missing_page_raises(self, client):
        with pytest.raises(ConfluenceNotFoundError):
            client.add_labels("nonexistent", ["x"])


# ---------------------------------------------------------------------------
# publish_load_test_report (convenience wrapper)
# ---------------------------------------------------------------------------

class TestPublishLoadTestReport:

    def test_creates_a_page(self, client):
        page = client.publish_load_test_report(
            space_key="PERF",
            parent_id="",
            run_id="run-001",
            composition_name="Checkout Flow",
            duration_minutes=35.0,
            slo_passed=True,
            report=_empty_report(),
        )
        assert page.id in client.page_ids()

    def test_title_contains_composition_and_run_id(self, client):
        page = client.publish_load_test_report(
            "PERF", "", "run-999", "Search API", 20.0, True, _empty_report()
        )
        assert "Search API" in page.title
        assert "run-999" in page.title

    def test_labels_include_alto_and_slo_passed(self, client):
        page = client.publish_load_test_report(
            "PERF", "", "run-001", "Checkout", 35.0, True, _empty_report()
        )
        labels = client.get_labels(page.id)
        assert "alto" in labels
        assert "slo-passed" in labels

    def test_labels_include_slo_failed_on_failure(self, client):
        page = client.publish_load_test_report(
            "PERF", "", "run-001", "Checkout", 35.0, False, _empty_report()
        )
        labels = client.get_labels(page.id)
        assert "slo-failed" in labels
        assert "slo-passed" not in labels

    def test_labels_include_run_id_tag(self, client):
        page = client.publish_load_test_report(
            "PERF", "", "run-abc", "Checkout", 35.0, True, _empty_report()
        )
        assert "alto-run-run-abc" in client.get_labels(page.id)

    def test_body_contains_run_id(self, client):
        page = client.publish_load_test_report(
            "PERF", "", "run-007", "Checkout", 35.0, True, _empty_report()
        )
        body = client.get_page(page.id)["body_storage"]
        assert "run-007" in body

    def test_body_contains_composition_name(self, client):
        page = client.publish_load_test_report(
            "PERF", "", "run-001", "Login Burst", 35.0, True, _empty_report()
        )
        body = client.get_page(page.id)["body_storage"]
        assert "Login Burst" in body


# ---------------------------------------------------------------------------
# build_report_page_storage
# ---------------------------------------------------------------------------

class TestBuildReportPageStorage:

    def test_contains_run_id(self):
        html = build_report_page_storage(
            run_id="run-001",
            composition_name="Checkout",
            duration_minutes=35.0,
            slo_passed=True,
            report=_empty_report(),
        )
        assert "run-001" in html

    def test_slo_passed_shows_passed(self):
        html = build_report_page_storage(
            "r1", "Checkout", 35.0, True, _empty_report()
        )
        assert "PASSED" in html

    def test_slo_failed_shows_failed(self):
        html = build_report_page_storage(
            "r1", "Checkout", 35.0, False, _empty_report()
        )
        assert "FAILED" in html

    def test_metrics_table_included_when_series_present(self):
        report = _empty_report()
        report.series = [_series("p99 latency", 350.0)]
        html = build_report_page_storage("r1", "Checkout", 35.0, True, report)
        assert "p99 latency" in html
        assert "Metrics Summary" in html

    def test_no_anomaly_message_when_clean(self):
        html = build_report_page_storage(
            "r1", "Checkout", 35.0, True, _empty_report()
        )
        assert "No anomalies detected" in html

    def test_anomaly_table_when_present(self):
        report = _empty_report()
        report.anomalies = [_anomaly()]
        html = build_report_page_storage("r1", "Checkout", 35.0, False, report)
        assert "p99 latency" in html
        assert "CRITICAL" in html

    def test_snapshot_image_included(self):
        report = _empty_report()
        report.anomalies = [_anomaly(snapshot_url="https://mock.dd.com/snap")]
        html = build_report_page_storage("r1", "Checkout", 35.0, False, report)
        assert "https://mock.dd.com/snap" in html
        assert "ri:url" in html

    def test_config_table_includes_target_vus(self):
        html = build_report_page_storage(
            "r1", "Checkout", 35.0, True, _empty_report(),
            target_vus=500, ramp_minutes=10, hold_minutes=25,
        )
        assert "500" in html
        assert "10" in html

    def test_xhtml_well_formed_basic(self):
        html = build_report_page_storage(
            "r1", "Checkout", 35.0, True, _empty_report()
        )
        # Every opened <tag> we emit must be closed
        assert html.count("<table>") == html.count("</table>")
        assert html.count("<tr>") == html.count("</tr>")
