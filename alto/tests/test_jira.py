"""
Tests for the Jira adapter.

All tests run against JiraMockClient — no network, no credentials required.
"""
from datetime import datetime, timezone

import pytest

from alto.adapters.jira import JiraMockClient, JiraNotFoundError
from alto.models.datadog import AnomalyEvent, Severity
from alto.models.jira import (
    DefectRequest,
    IssueType,
    Priority,
    adf_doc,
    adf_doc_rich,
    build_anomaly_description,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def client() -> JiraMockClient:
    return JiraMockClient(project_key="ALTO")


def _anomaly(severity: Severity = Severity.CRITICAL) -> AnomalyEvent:
    return AnomalyEvent(
        timestamp=datetime.now(timezone.utc),
        metric_name="p99 latency",
        current_value=1840.0,
        threshold_value=1000.0,
        severity=severity,
        unit="ms",
        dd_query="avg:trace.web.request.p99{*}",
        snapshot_url="https://mock.datadoghq.com/snap?q=p99",
    )


def _request(project_key: str = "ALTO") -> DefectRequest:
    return DefectRequest(
        summary="[ALTO] CRITICAL: p99 latency spike",
        description_adf=adf_doc("p99 exceeded 1000ms during Checkout Flow run-001"),
        project_key=project_key,
        issue_type=IssueType.BUG,
        priority=Priority.CRITICAL,
        labels=["alto", "load-test"],
        run_id="run-001",
    )


# ---------------------------------------------------------------------------
# create_issue
# ---------------------------------------------------------------------------

class TestCreateIssue:

    def test_returns_created_issue(self, client):
        issue = client.create_issue(_request())
        assert issue.key.startswith("ALTO-")

    def test_key_uses_project_prefix(self, client):
        issue = client.create_issue(_request(project_key="PERF"))
        assert issue.key.startswith("PERF-")

    def test_sequential_keys(self, client):
        k1 = client.create_issue(_request()).key
        k2 = client.create_issue(_request()).key
        assert k1 != k2
        n1 = int(k1.split("-")[1])
        n2 = int(k2.split("-")[1])
        assert n2 == n1 + 1

    def test_url_contains_key(self, client):
        issue = client.create_issue(_request())
        assert issue.key in issue.url

    def test_summary_stored(self, client):
        req = _request()
        issue = client.create_issue(req)
        stored = client.get_issue(issue.key)
        assert stored["summary"] == req.summary

    def test_priority_stored(self, client):
        issue = client.create_issue(_request())
        assert client.get_issue(issue.key)["priority"] == Priority.CRITICAL.value

    def test_labels_stored(self, client):
        req = _request()
        req.labels = ["alto", "load-test", "severity-critical"]
        issue = client.create_issue(req)
        assert "alto" in client.get_issue(issue.key)["labels"]

    def test_run_id_stored(self, client):
        issue = client.create_issue(_request())
        assert client.get_issue(issue.key)["run_id"] == "run-001"

    def test_issue_key_in_issue_keys_list(self, client):
        issue = client.create_issue(_request())
        assert issue.key in client.issue_keys()


# ---------------------------------------------------------------------------
# add_attachment
# ---------------------------------------------------------------------------

class TestAddAttachment:

    def test_returns_attachment_result(self, client):
        issue = client.create_issue(_request())
        result = client.add_attachment(issue.key, "snapshot.png", b"\x89PNG...")
        assert result.filename == "snapshot.png"

    def test_attachment_stored(self, client):
        issue = client.create_issue(_request())
        client.add_attachment(issue.key, "chart.png", b"data")
        assert len(client.get_attachments(issue.key)) == 1

    def test_attachment_size_recorded(self, client):
        issue = client.create_issue(_request())
        data = b"x" * 1024
        result = client.add_attachment(issue.key, "big.png", data)
        assert result.size == 1024

    def test_multiple_attachments(self, client):
        issue = client.create_issue(_request())
        client.add_attachment(issue.key, "a.png", b"a")
        client.add_attachment(issue.key, "b.png", b"b")
        assert len(client.get_attachments(issue.key)) == 2

    def test_attachment_to_missing_issue_raises(self, client):
        with pytest.raises(JiraNotFoundError):
            client.add_attachment("ALTO-999", "file.png", b"data")


# ---------------------------------------------------------------------------
# add_comment
# ---------------------------------------------------------------------------

class TestAddComment:

    def test_returns_comment_result(self, client):
        issue = client.create_issue(_request())
        result = client.add_comment(issue.key, "Investigating spike.")
        assert result.issue_key == issue.key

    def test_comment_stored(self, client):
        issue = client.create_issue(_request())
        client.add_comment(issue.key, "First observation.")
        assert len(client.get_comments(issue.key)) == 1

    def test_comment_text_preserved(self, client):
        issue = client.create_issue(_request())
        client.add_comment(issue.key, "Root cause: DB pool exhaustion.")
        assert client.get_comments(issue.key)[0].body == "Root cause: DB pool exhaustion."

    def test_multiple_comments(self, client):
        issue = client.create_issue(_request())
        client.add_comment(issue.key, "Comment 1")
        client.add_comment(issue.key, "Comment 2")
        assert len(client.get_comments(issue.key)) == 2

    def test_comment_to_missing_issue_raises(self, client):
        with pytest.raises(JiraNotFoundError):
            client.add_comment("ALTO-999", "text")


# ---------------------------------------------------------------------------
# transition_issue
# ---------------------------------------------------------------------------

class TestTransitionIssue:

    def test_transition_does_not_raise(self, client):
        issue = client.create_issue(_request())
        client.transition_issue(issue.key, "In Progress")  # should not raise

    def test_transition_recorded(self, client):
        issue = client.create_issue(_request())
        client.transition_issue(issue.key, "In Progress")
        assert "In Progress" in client._transitions[issue.key]

    def test_multiple_transitions(self, client):
        issue = client.create_issue(_request())
        client.transition_issue(issue.key, "In Progress")
        client.transition_issue(issue.key, "Done")
        assert client._transitions[issue.key] == ["In Progress", "Done"]

    def test_transition_missing_issue_raises(self, client):
        with pytest.raises(JiraNotFoundError):
            client.transition_issue("ALTO-999", "Done")


# ---------------------------------------------------------------------------
# get_issue
# ---------------------------------------------------------------------------

class TestGetIssue:

    def test_get_existing_issue(self, client):
        issue = client.create_issue(_request())
        data = client.get_issue(issue.key)
        assert data["key"] == issue.key

    def test_get_missing_issue_raises(self, client):
        with pytest.raises(JiraNotFoundError):
            client.get_issue("ALTO-999")


# ---------------------------------------------------------------------------
# create_anomaly_defect (convenience wrapper)
# ---------------------------------------------------------------------------

class TestCreateAnomalyDefect:

    def test_creates_issue_for_critical(self, client):
        issue = client.create_anomaly_defect(
            anomaly=_anomaly(Severity.CRITICAL),
            run_id="run-001",
            composition_name="Checkout Flow",
            project_key="ALTO",
        )
        assert issue.key.startswith("ALTO-")

    def test_critical_anomaly_maps_to_critical_priority(self, client):
        issue = client.create_anomaly_defect(
            _anomaly(Severity.CRITICAL), "run-001", "Checkout Flow", "ALTO"
        )
        assert client.get_issue(issue.key)["priority"] == Priority.CRITICAL.value

    def test_warning_anomaly_maps_to_high_priority(self, client):
        issue = client.create_anomaly_defect(
            _anomaly(Severity.WARNING), "run-001", "Checkout Flow", "ALTO"
        )
        assert client.get_issue(issue.key)["priority"] == Priority.HIGH.value

    def test_summary_contains_metric_name(self, client):
        issue = client.create_anomaly_defect(
            _anomaly(), "run-001", "Checkout Flow", "ALTO"
        )
        assert "p99 latency" in issue.summary

    def test_summary_contains_run_id(self, client):
        issue = client.create_anomaly_defect(
            _anomaly(), "run-999", "Checkout Flow", "ALTO"
        )
        assert "run-999" in issue.summary

    def test_labels_include_alto_and_severity(self, client):
        issue = client.create_anomaly_defect(
            _anomaly(Severity.CRITICAL), "run-001", "Checkout Flow", "ALTO"
        )
        labels = client.get_issue(issue.key)["labels"]
        assert "alto" in labels
        assert "severity-critical" in labels

    def test_labels_include_run_id_tag(self, client):
        issue = client.create_anomaly_defect(
            _anomaly(), "run-abc", "Checkout Flow", "ALTO"
        )
        labels = client.get_issue(issue.key)["labels"]
        assert "alto-run-run-abc" in labels


# ---------------------------------------------------------------------------
# ADF helpers
# ---------------------------------------------------------------------------

class TestAdfHelpers:

    def test_adf_doc_structure(self):
        doc = adf_doc("Hello world")
        assert doc["type"] == "doc"
        assert doc["version"] == 1
        assert doc["content"][0]["type"] == "paragraph"

    def test_adf_doc_multiple_paragraphs(self):
        doc = adf_doc("Para 1", "Para 2")
        assert len(doc["content"]) == 2

    def test_adf_doc_rich_has_headings(self):
        doc = adf_doc_rich([("Summary", "Some summary text")])
        types = [b["type"] for b in doc["content"]]
        assert "heading" in types
        assert "paragraph" in types

    def test_build_anomaly_description_contains_run_id(self):
        desc = build_anomaly_description(
            run_id="run-001",
            composition_name="Checkout",
            metric_name="p99 latency",
            current_value=1840.0,
            threshold_value=1000.0,
            severity="CRITICAL",
            unit="ms",
        )
        # Flatten all text nodes and check
        texts = _flatten_adf_texts(desc)
        assert any("run-001" in t for t in texts)

    def test_build_anomaly_description_contains_snapshot_url(self):
        desc = build_anomaly_description(
            run_id="r1", composition_name="X",
            metric_name="cpu", current_value=88.0, threshold_value=85.0,
            severity="CRITICAL", snapshot_url="https://mock.dd.com/snap",
        )
        texts = _flatten_adf_texts(desc)
        assert any("https://mock.dd.com/snap" in t for t in texts)


def _flatten_adf_texts(node: dict) -> list[str]:
    """Recursively collect all text values from an ADF node."""
    texts: list[str] = []
    if node.get("type") == "text":
        texts.append(node.get("text", ""))
    for child in node.get("content", []):
        texts.extend(_flatten_adf_texts(child))
    return texts
