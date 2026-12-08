"""
Jira domain objects used by ALTO.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


class IssueType(str, Enum):
    BUG   = "Bug"
    TASK  = "Task"
    STORY = "Story"


class Priority(str, Enum):
    CRITICAL = "Critical"   # maps to Jira "Highest" or "Critical"
    HIGH     = "High"
    MEDIUM   = "Medium"
    LOW      = "Low"


@dataclass
class DefectRequest:
    """
    All the information needed to open a Jira defect for one anomaly.

    summary          : one-line issue title
    description_adf  : Atlassian Document Format body (dict); use adf_doc() helper
    project_key      : Jira project key, e.g. "PERF" or "ALTO"
    issue_type       : Bug / Task / Story
    priority         : maps to Jira priority field
    labels           : list of string labels attached to the issue
    run_id           : CloudTest run id — stored as a label for JQL queries
    composition_name : human label for the composition that was running
    """
    summary: str
    description_adf: dict
    project_key: str
    issue_type: IssueType = IssueType.BUG
    priority: Priority = Priority.HIGH
    labels: list[str] = field(default_factory=list)
    run_id: str = ""
    composition_name: str = ""


@dataclass
class CreatedIssue:
    """
    Minimal reference returned after a Jira issue is created.

    key  : Jira issue key, e.g. "ALTO-42"
    id   : internal numeric id as a string
    url  : browse URL for the issue
    """
    key: str
    id: str
    url: str
    summary: str = ""
    priority: Priority = Priority.HIGH


@dataclass
class AttachmentResult:
    attachment_id: str
    filename: str
    size: int = 0


@dataclass
class CommentResult:
    comment_id: str
    issue_key: str
    body: str
    created: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# Atlassian Document Format (ADF) helpers
# ---------------------------------------------------------------------------

def adf_doc(*paragraphs: str) -> dict:
    """
    Build a minimal ADF document from plain-text paragraph strings.
    Jira REST API v3 requires ADF for description / comment bodies.
    """
    content = [_adf_paragraph(p) for p in paragraphs]
    return {"version": 1, "type": "doc", "content": content}


def adf_doc_rich(sections: list[tuple[str, str]]) -> dict:
    """
    Build an ADF document from (heading, body_text) pairs.
    Each heading becomes an h3; body becomes a paragraph.
    """
    content: list[dict] = []
    for heading, body in sections:
        content.append({
            "type": "heading",
            "attrs": {"level": 3},
            "content": [{"type": "text", "text": heading}],
        })
        content.append(_adf_paragraph(body))
    return {"version": 1, "type": "doc", "content": content}


def _adf_paragraph(text: str) -> dict:
    return {
        "type": "paragraph",
        "content": [{"type": "text", "text": text}],
    }


def build_anomaly_description(
    run_id: str,
    composition_name: str,
    metric_name: str,
    current_value: float,
    threshold_value: float,
    severity: str,
    unit: str = "",
    dd_query: str = "",
    snapshot_url: str = "",
    elapsed_minutes: float = 0.0,
) -> dict:
    """
    Build the ADF description body for an anomaly defect.
    Returns an ADF doc dict suitable for DefectRequest.description_adf.
    """
    val = f"{current_value:.2f}{unit}"
    thr = f"{threshold_value:.2f}{unit}"
    elapsed_text = f"{elapsed_minutes:.1f} min into the test" if elapsed_minutes else "during the test"

    sections = [
        (
            "Summary",
            f"{severity} anomaly detected on '{metric_name}' {elapsed_text}. "
            f"Observed value {val} exceeded the {severity.lower()} threshold of {thr}.",
        ),
        (
            "Test Context",
            f"Run ID: {run_id}\n"
            f"Composition: {composition_name}\n"
            f"Metric: {metric_name}\n"
            f"Value: {val}  |  Threshold: {thr}  |  Severity: {severity}",
        ),
        (
            "Datadog Query",
            dd_query or "(not available — check Datadog dashboard)",
        ),
    ]

    if snapshot_url:
        sections.append((
            "Evidence",
            f"Datadog graph snapshot: {snapshot_url}",
        ))

    sections.append((
        "Investigation Steps",
        "1. Review the Datadog graph snapshot linked above.\n"
        "2. Check application logs for the spike window.\n"
        "3. Identify if the anomaly is infrastructure-related (CPU/DB) or "
        "application-code-related (latency/error rate).\n"
        "4. Determine whether the issue self-resolved or persisted after the test.",
    ))

    return adf_doc_rich(sections)
