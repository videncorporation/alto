"""
Jira adapter for ALTO.

Two implementations behind one interface:
  - JiraClient     : real Atlassian Cloud REST API v3
  - JiraMockClient : in-memory fake for local development and CI

The real client uses HTTP Basic auth (email + API token).  Tokens must be
loaded from Azure Key Vault or AWS Secrets Manager — never hardcoded.

Atlassian REST API docs:
  Create issue   : POST /rest/api/3/issue
  Attachments    : POST /rest/api/3/issue/{key}/attachments
  Comments       : POST /rest/api/3/issue/{key}/comment
  Transitions    : POST /rest/api/3/issue/{key}/transitions
  List trans.    : GET  /rest/api/3/issue/{key}/transitions
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from alto.models.datadog import AnomalyEvent, Severity
from alto.models.jira import (
    AttachmentResult,
    CommentResult,
    CreatedIssue,
    DefectRequest,
    IssueType,
    Priority,
    adf_doc,
    build_anomaly_description,
)

log = logging.getLogger(__name__)

_ALTO_LABEL   = "alto"
_SOURCE_LABEL = "load-test"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class JiraError(Exception):
    """Base class for all Jira adapter errors."""

class JiraAuthError(JiraError):
    """Raised on 401/403 — invalid email or API token."""

class JiraNotFoundError(JiraError):
    """Raised on 404 — project key or issue key does not exist."""

class JiraValidationError(JiraError):
    """Raised on 400 — field validation failure from Jira."""


# ---------------------------------------------------------------------------
# Severity → Priority mapping
# ---------------------------------------------------------------------------

_SEVERITY_TO_PRIORITY: dict[Severity, Priority] = {
    Severity.CRITICAL: Priority.CRITICAL,
    Severity.WARNING:  Priority.HIGH,
}


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class BaseJiraClient(ABC):

    @abstractmethod
    def create_issue(self, request: DefectRequest) -> CreatedIssue:
        """
        Open a new Jira issue.
        Returns a CreatedIssue with the key, id, and browse URL.
        """

    @abstractmethod
    def add_attachment(
        self,
        issue_key: str,
        filename: str,
        data: bytes,
        content_type: str = "image/png",
    ) -> AttachmentResult:
        """Attach a file (e.g. Datadog PNG snapshot) to an existing issue."""

    @abstractmethod
    def add_comment(self, issue_key: str, text: str) -> CommentResult:
        """Add a plain-text comment to an issue."""

    @abstractmethod
    def transition_issue(self, issue_key: str, transition_name: str) -> None:
        """
        Move an issue to a new workflow state.
        transition_name is matched case-insensitively against available transitions.
        Raises JiraNotFoundError if no matching transition is found.
        """

    @abstractmethod
    def get_issue(self, issue_key: str) -> dict:
        """Return the raw Jira issue dict (fields included)."""

    # ------------------------------------------------------------------
    # Shared convenience wrapper
    # ------------------------------------------------------------------

    def create_anomaly_defect(
        self,
        anomaly: AnomalyEvent,
        run_id: str,
        composition_name: str,
        project_key: str,
        elapsed_minutes: float = 0.0,
    ) -> CreatedIssue:
        """
        Build and file a Jira defect from an AnomalyEvent in one call.

        Labels applied automatically:
          alto, load-test, alto-run-{run_id}, severity-{WARNING|CRITICAL}
        """
        priority = _SEVERITY_TO_PRIORITY.get(anomaly.severity, Priority.HIGH)
        summary = (
            f"[ALTO] {anomaly.severity.value}: {anomaly.metric_name} "
            f"= {anomaly.current_value:.1f}{anomaly.unit} "
            f"during {composition_name} ({run_id})"
        )
        description = build_anomaly_description(
            run_id=run_id,
            composition_name=composition_name,
            metric_name=anomaly.metric_name,
            current_value=anomaly.current_value,
            threshold_value=anomaly.threshold_value,
            severity=anomaly.severity.value,
            unit=anomaly.unit,
            dd_query=anomaly.dd_query,
            snapshot_url=anomaly.snapshot_url,
            elapsed_minutes=elapsed_minutes,
        )
        labels = [
            _ALTO_LABEL,
            _SOURCE_LABEL,
            f"alto-run-{run_id}",
            f"severity-{anomaly.severity.value.lower()}",
        ]
        request = DefectRequest(
            summary=summary,
            description_adf=description,
            project_key=project_key,
            issue_type=IssueType.BUG,
            priority=priority,
            labels=labels,
            run_id=run_id,
            composition_name=composition_name,
        )
        issue = self.create_issue(request)
        log.info(
            "[Jira] Created defect %s for anomaly '%s' in run %s",
            issue.key, anomaly.metric_name, run_id,
        )
        return issue


# ---------------------------------------------------------------------------
# Real Jira client
# ---------------------------------------------------------------------------

def _build_session(retries: int = 3) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=retries,
        backoff_factor=1.5,
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=["GET", "POST", "PUT"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    return session


class JiraClient(BaseJiraClient):
    """
    Real Atlassian Cloud Jira client (REST API v3).

    Args:
        domain    : Atlassian Cloud subdomain, e.g. "myorg" for myorg.atlassian.net
        email     : Atlassian account email (used for Basic auth)
        api_token : Jira API token (from id.atlassian.com/manage-profile/security)
        timeout   : HTTP timeout in seconds

    Secrets must come from Azure Key Vault or AWS Secrets Manager.
    """

    def __init__(
        self,
        domain: str,
        email: str,
        api_token: str,
        timeout: int = 30,
    ) -> None:
        self._base = f"https://{domain}.atlassian.net/rest/api/3"
        self._browse = f"https://{domain}.atlassian.net/browse"
        self._timeout = timeout
        self._session = _build_session()
        self._session.auth = (email, api_token)
        self._session.headers.update({
            "Accept": "application/json",
            "Content-Type": "application/json",
        })

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    def _get(self, path: str, params: Optional[dict] = None) -> dict:
        resp = self._session.get(
            f"{self._base}{path}", params=params, timeout=self._timeout
        )
        self._raise(resp)
        return resp.json()

    def _post(self, path: str, body: dict) -> dict:
        resp = self._session.post(
            f"{self._base}{path}", json=body, timeout=self._timeout
        )
        self._raise(resp)
        return resp.json()

    def _post_multipart(self, path: str, filename: str, data: bytes, content_type: str) -> dict:
        # Jira attachments use multipart/form-data; must NOT set Content-Type header on session
        headers = {
            "X-Atlassian-Token": "no-check",   # required by Jira XSRF guard
            "Accept": "application/json",
        }
        files = {"file": (filename, data, content_type)}
        resp = self._session.post(
            f"{self._base}{path}",
            files=files,
            headers=headers,
            timeout=self._timeout,
        )
        self._raise(resp)
        return resp.json()

    def _post_no_content(self, path: str, body: dict) -> None:
        resp = self._session.post(
            f"{self._base}{path}", json=body, timeout=self._timeout
        )
        self._raise(resp)

    @staticmethod
    def _raise(resp: requests.Response) -> None:
        if resp.status_code in (401, 403):
            raise JiraAuthError(
                f"Jira returned {resp.status_code}. Check email and API token."
            )
        if resp.status_code == 404:
            raise JiraNotFoundError(
                f"Jira returned 404 for {resp.url}. "
                "Check project key or issue key."
            )
        if resp.status_code == 400:
            raise JiraValidationError(
                f"Jira returned 400: {resp.text[:300]}"
            )
        resp.raise_for_status()

    # ------------------------------------------------------------------
    # Interface implementation
    # ------------------------------------------------------------------

    def create_issue(self, request: DefectRequest) -> CreatedIssue:
        body = {
            "fields": {
                "project":     {"key": request.project_key},
                "summary":     request.summary,
                "description": request.description_adf,
                "issuetype":   {"name": request.issue_type.value},
                "priority":    {"name": request.priority.value},
                "labels":      request.labels,
            }
        }
        data = self._post("/issue", body)
        key = data["key"]
        log.info("[Jira] Created issue %s", key)
        return CreatedIssue(
            key=key,
            id=str(data["id"]),
            url=f"{self._browse}/{key}",
            summary=request.summary,
            priority=request.priority,
        )

    def add_attachment(
        self,
        issue_key: str,
        filename: str,
        data: bytes,
        content_type: str = "image/png",
    ) -> AttachmentResult:
        result = self._post_multipart(
            f"/issue/{issue_key}/attachments", filename, data, content_type
        )
        # Jira returns a list even for a single file
        attachment = result[0] if isinstance(result, list) else result
        log.info("[Jira] Attached %s to %s", filename, issue_key)
        return AttachmentResult(
            attachment_id=str(attachment.get("id", "")),
            filename=filename,
            size=attachment.get("size", len(data)),
        )

    def add_comment(self, issue_key: str, text: str) -> CommentResult:
        body = {"body": adf_doc(text)}
        data = self._post(f"/issue/{issue_key}/comment", body)
        log.info("[Jira] Added comment to %s", issue_key)
        return CommentResult(
            comment_id=str(data.get("id", "")),
            issue_key=issue_key,
            body=text,
        )

    def transition_issue(self, issue_key: str, transition_name: str) -> None:
        transitions = self._get(f"/issue/{issue_key}/transitions")
        target = None
        for t in transitions.get("transitions", []):
            if t["name"].lower() == transition_name.lower():
                target = t["id"]
                break
        if target is None:
            available = [t["name"] for t in transitions.get("transitions", [])]
            raise JiraNotFoundError(
                f"Transition '{transition_name}' not found on {issue_key}. "
                f"Available: {available}"
            )
        self._post_no_content(
            f"/issue/{issue_key}/transitions",
            {"transition": {"id": target}},
        )
        log.info("[Jira] Transitioned %s → %s", issue_key, transition_name)

    def get_issue(self, issue_key: str) -> dict:
        return self._get(f"/issue/{issue_key}")


# ---------------------------------------------------------------------------
# Mock Jira client
# ---------------------------------------------------------------------------

class JiraMockClient(BaseJiraClient):
    """
    In-memory Jira fake — no network calls.

    Issues are stored in self.issues keyed by issue key (e.g. "ALTO-1").
    Attachments and comments are stored per issue key.

    Args:
        project_key : default project key prefix for generated issue keys
        domain      : used to build browse URLs (default "mock")
    """

    def __init__(
        self,
        project_key: str = "ALTO",
        domain: str = "mock",
    ) -> None:
        self._project_key = project_key
        self._browse = f"https://{domain}.atlassian.net/browse"
        self._counter = 0
        self.issues: dict[str, dict] = {}
        self.attachments: dict[str, list[AttachmentResult]] = {}
        self.comments: dict[str, list[CommentResult]] = {}
        self._transitions: dict[str, list[str]] = {}  # issue_key → history

    # ------------------------------------------------------------------
    # Test helpers
    # ------------------------------------------------------------------

    def issue_keys(self) -> list[str]:
        return list(self.issues.keys())

    def get_comments(self, issue_key: str) -> list[CommentResult]:
        return list(self.comments.get(issue_key, []))

    def get_attachments(self, issue_key: str) -> list[AttachmentResult]:
        return list(self.attachments.get(issue_key, []))

    def _next_key(self, project_key: str) -> str:
        self._counter += 1
        return f"{project_key}-{self._counter}"

    # ------------------------------------------------------------------
    # Interface implementation
    # ------------------------------------------------------------------

    def create_issue(self, request: DefectRequest) -> CreatedIssue:
        key = self._next_key(request.project_key)
        issue_dict = {
            "key":     key,
            "id":      str(self._counter),
            "summary": request.summary,
            "priority": request.priority.value,
            "labels":  list(request.labels),
            "issuetype": request.issue_type.value,
            "run_id":  request.run_id,
            "composition": request.composition_name,
        }
        self.issues[key] = issue_dict
        self.attachments[key] = []
        self.comments[key] = []
        self._transitions[key] = []
        log.info("[MOCK-Jira] Created issue %s: %s", key, request.summary)
        return CreatedIssue(
            key=key,
            id=str(self._counter),
            url=f"{self._browse}/{key}",
            summary=request.summary,
            priority=request.priority,
        )

    def add_attachment(
        self,
        issue_key: str,
        filename: str,
        data: bytes,
        content_type: str = "image/png",
    ) -> AttachmentResult:
        if issue_key not in self.issues:
            raise JiraNotFoundError(f"Issue {issue_key} not found in mock")
        result = AttachmentResult(
            attachment_id=f"att-{len(self.attachments[issue_key]) + 1}",
            filename=filename,
            size=len(data),
        )
        self.attachments[issue_key].append(result)
        log.info("[MOCK-Jira] Attached %s to %s (%d bytes)", filename, issue_key, len(data))
        return result

    def add_comment(self, issue_key: str, text: str) -> CommentResult:
        if issue_key not in self.issues:
            raise JiraNotFoundError(f"Issue {issue_key} not found in mock")
        result = CommentResult(
            comment_id=f"cmt-{len(self.comments[issue_key]) + 1}",
            issue_key=issue_key,
            body=text,
        )
        self.comments[issue_key].append(result)
        log.info("[MOCK-Jira] Added comment to %s", issue_key)
        return result

    def transition_issue(self, issue_key: str, transition_name: str) -> None:
        if issue_key not in self.issues:
            raise JiraNotFoundError(f"Issue {issue_key} not found in mock")
        self._transitions[issue_key].append(transition_name)
        log.info("[MOCK-Jira] Transitioned %s → %s", issue_key, transition_name)

    def get_issue(self, issue_key: str) -> dict:
        if issue_key not in self.issues:
            raise JiraNotFoundError(f"Issue {issue_key} not found in mock")
        return dict(self.issues[issue_key])
