"""
Confluence adapter for ALTO.

Two implementations behind one interface:
  - ConfluenceClient     : real Atlassian Cloud REST API v2
  - ConfluenceMockClient : in-memory fake for local development and CI

The real client uses HTTP Basic auth (email + API token).  Tokens must be
loaded from Azure Key Vault or AWS Secrets Manager — never hardcoded.

Atlassian Confluence Cloud REST API v2 docs:
  Create page  : POST  /wiki/api/v2/pages
  Update page  : PUT   /wiki/api/v2/pages/{id}
  Get page     : GET   /wiki/api/v2/pages/{id}
  Add labels   : POST  /wiki/api/v2/pages/{id}/labels
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from alto.models.confluence import (
    CreatedPage,
    PageRequest,
    PageStatus,
    UpdatedPage,
    build_report_page_storage,
)
from alto.models.datadog import LoadTestReport

log = logging.getLogger(__name__)

_ALTO_LABEL   = "alto"
_SOURCE_LABEL = "load-test"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ConfluenceError(Exception):
    """Base class for all Confluence adapter errors."""

class ConfluenceAuthError(ConfluenceError):
    """Raised on 401/403 — invalid email or API token."""

class ConfluenceNotFoundError(ConfluenceError):
    """Raised on 404 — space key or page id does not exist."""

class ConfluenceConflictError(ConfluenceError):
    """Raised on 409 — duplicate title or stale version number."""


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class BaseConfluenceClient(ABC):

    @abstractmethod
    def create_page(self, request: PageRequest) -> CreatedPage:
        """
        Create a new Confluence page.
        Returns a CreatedPage with id, title, URL, and version number.
        """

    @abstractmethod
    def update_page(
        self,
        page_id: str,
        title: str,
        body_storage: str,
        version: int,
        status: PageStatus = PageStatus.CURRENT,
    ) -> UpdatedPage:
        """
        Replace the content of an existing page.
        version must be current_version + 1 (Confluence optimistic locking).
        """

    @abstractmethod
    def get_page(self, page_id: str) -> dict:
        """Return the raw Confluence page dict (body.storage included)."""

    @abstractmethod
    def add_labels(self, page_id: str, labels: list[str]) -> None:
        """Attach string labels to a page."""

    # ------------------------------------------------------------------
    # Shared convenience wrapper
    # ------------------------------------------------------------------

    def publish_load_test_report(
        self,
        space_key: str,
        parent_id: str,
        run_id: str,
        composition_name: str,
        duration_minutes: float,
        slo_passed: bool,
        report: LoadTestReport,
        target_vus: int = 0,
        ramp_minutes: int = 0,
        hold_minutes: int = 0,
        region: str = "",
    ) -> CreatedPage:
        """
        Build and publish a full load test report page in one call.

        The page title is: "ALTO Load Test Report — {composition_name} [{run_id}]"
        Labels applied automatically: alto, load-test, alto-run-{run_id},
          slo-passed or slo-failed.
        """
        title = f"ALTO Load Test Report — {composition_name} [{run_id}]"
        body  = build_report_page_storage(
            run_id=run_id,
            composition_name=composition_name,
            duration_minutes=duration_minutes,
            slo_passed=slo_passed,
            report=report,
            target_vus=target_vus,
            ramp_minutes=ramp_minutes,
            hold_minutes=hold_minutes,
            region=region,
        )
        slo_tag = "slo-passed" if slo_passed else "slo-failed"
        labels  = [_ALTO_LABEL, _SOURCE_LABEL, f"alto-run-{run_id}", slo_tag]

        page = self.create_page(PageRequest(
            title=title,
            space_key=space_key,
            body_storage=body,
            parent_id=parent_id,
            labels=labels,
        ))
        log.info(
            "[Confluence] Published report page %s for run %s: %s",
            page.id, run_id, page.url,
        )
        return page


# ---------------------------------------------------------------------------
# Real Confluence client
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


class ConfluenceClient(BaseConfluenceClient):
    """
    Real Atlassian Cloud Confluence client (REST API v2).

    Args:
        domain    : Atlassian Cloud subdomain, e.g. "myorg" for myorg.atlassian.net
        email     : Atlassian account email (used for Basic auth)
        api_token : Confluence API token (same token as Jira)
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
        self._base   = f"https://{domain}.atlassian.net/wiki/api/v2"
        self._browse = f"https://{domain}.atlassian.net/wiki/spaces"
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

    def _put(self, path: str, body: dict) -> dict:
        resp = self._session.put(
            f"{self._base}{path}", json=body, timeout=self._timeout
        )
        self._raise(resp)
        return resp.json()

    @staticmethod
    def _raise(resp: requests.Response) -> None:
        if resp.status_code in (401, 403):
            raise ConfluenceAuthError(
                f"Confluence returned {resp.status_code}. Check email and API token."
            )
        if resp.status_code == 404:
            raise ConfluenceNotFoundError(
                f"Confluence returned 404 for {resp.url}."
            )
        if resp.status_code == 409:
            raise ConfluenceConflictError(
                f"Confluence returned 409: {resp.text[:200]}"
            )
        resp.raise_for_status()

    # ------------------------------------------------------------------
    # Interface implementation
    # ------------------------------------------------------------------

    def create_page(self, request: PageRequest) -> CreatedPage:
        body: dict = {
            "title":   request.title,
            "spaceId": request.space_key,   # v2 uses spaceId; caller may pass key
            "status":  request.status.value,
            "body": {
                "representation": "storage",
                "value": request.body_storage,
            },
        }
        if request.parent_id:
            body["parentId"] = request.parent_id

        data = self._post("/pages", body)
        page_id = str(data["id"])

        # Attach labels after creation (separate API call in v2)
        if request.labels:
            self.add_labels(page_id, request.labels)

        url = data.get("_links", {}).get("webui", f"{self._browse}/{request.space_key}/pages/{page_id}")
        log.info("[Confluence] Created page %s: %s", page_id, request.title)
        return CreatedPage(
            id=page_id,
            title=request.title,
            url=url,
            version=data.get("version", {}).get("number", 1),
            space_key=request.space_key,
        )

    def update_page(
        self,
        page_id: str,
        title: str,
        body_storage: str,
        version: int,
        status: PageStatus = PageStatus.CURRENT,
    ) -> UpdatedPage:
        body = {
            "id":      page_id,
            "title":   title,
            "status":  status.value,
            "version": {"number": version},
            "body": {
                "representation": "storage",
                "value": body_storage,
            },
        }
        data = self._put(f"/pages/{page_id}", body)
        url  = data.get("_links", {}).get("webui", f"{self._browse}/-/pages/{page_id}")
        log.info("[Confluence] Updated page %s to version %d", page_id, version)
        return UpdatedPage(
            id=page_id,
            title=title,
            url=url,
            version=version,
        )

    def get_page(self, page_id: str) -> dict:
        return self._get(f"/pages/{page_id}", params={"body-format": "storage"})

    def add_labels(self, page_id: str, labels: list[str]) -> None:
        payload = [{"prefix": "global", "name": lbl} for lbl in labels]
        self._post(f"/pages/{page_id}/labels", payload)
        log.info("[Confluence] Added %d labels to page %s", len(labels), page_id)


# ---------------------------------------------------------------------------
# Mock Confluence client
# ---------------------------------------------------------------------------

class ConfluenceMockClient(BaseConfluenceClient):
    """
    In-memory Confluence fake — no network calls.

    Pages are stored in self.pages keyed by page id.
    Labels are stored per page id.

    Args:
        domain : used to build browse URLs (default "mock")
    """

    def __init__(self, domain: str = "mock") -> None:
        self._browse = f"https://{domain}.atlassian.net/wiki/spaces"
        self._counter = 0
        self.pages:  dict[str, dict] = {}
        self.labels: dict[str, list[str]] = {}

    # ------------------------------------------------------------------
    # Test helpers
    # ------------------------------------------------------------------

    def page_ids(self) -> list[str]:
        return list(self.pages.keys())

    def get_labels(self, page_id: str) -> list[str]:
        return list(self.labels.get(page_id, []))

    def _next_id(self) -> str:
        self._counter += 1
        return f"mock-page-{self._counter:04d}"

    # ------------------------------------------------------------------
    # Interface implementation
    # ------------------------------------------------------------------

    def create_page(self, request: PageRequest) -> CreatedPage:
        page_id = self._next_id()
        self.pages[page_id] = {
            "id":           page_id,
            "title":        request.title,
            "space_key":    request.space_key,
            "parent_id":    request.parent_id,
            "body_storage": request.body_storage,
            "status":       request.status.value,
            "version":      1,
        }
        self.labels[page_id] = list(request.labels)
        url = f"{self._browse}/{request.space_key}/pages/{page_id}"
        log.info("[MOCK-Confluence] Created page %s: %s", page_id, request.title)
        return CreatedPage(
            id=page_id,
            title=request.title,
            url=url,
            version=1,
            space_key=request.space_key,
        )

    def update_page(
        self,
        page_id: str,
        title: str,
        body_storage: str,
        version: int,
        status: PageStatus = PageStatus.CURRENT,
    ) -> UpdatedPage:
        if page_id not in self.pages:
            raise ConfluenceNotFoundError(f"Page {page_id} not found in mock")
        self.pages[page_id].update({
            "title":        title,
            "body_storage": body_storage,
            "version":      version,
            "status":       status.value,
        })
        url = self.pages[page_id].get(
            "url",
            f"{self._browse}/-/pages/{page_id}",
        )
        log.info("[MOCK-Confluence] Updated page %s to version %d", page_id, version)
        return UpdatedPage(id=page_id, title=title, url=url, version=version)

    def get_page(self, page_id: str) -> dict:
        if page_id not in self.pages:
            raise ConfluenceNotFoundError(f"Page {page_id} not found in mock")
        return dict(self.pages[page_id])

    def add_labels(self, page_id: str, labels: list[str]) -> None:
        if page_id not in self.pages:
            raise ConfluenceNotFoundError(f"Page {page_id} not found in mock")
        existing = self.labels.setdefault(page_id, [])
        for lbl in labels:
            if lbl not in existing:
                existing.append(lbl)
        log.info("[MOCK-Confluence] Added %d labels to page %s", len(labels), page_id)
