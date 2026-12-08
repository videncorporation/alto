"""
Microsoft Teams adapter for ALTO.

Two implementations behind one interface:
  - TeamsClient     : real Azure Bot Framework REST API (proactive messaging)
  - TeamsMockClient : in-memory fake for local development and CI

The bot sends proactive messages into a Teams channel using the Bot Framework
v3 Conversations API.  Incoming SRE messages arrive via a webhook POST handled
by the caller (FastAPI / aiohttp route) which calls `inject_message()` on the
mock, or processes the Bot Framework activity JSON for the real client.

Azure Bot Framework REST API docs:
  Token endpoint : https://login.microsoftonline.com/botframework.com/oauth2/v2.0/token
  Send activity  : {service_url}/v3/conversations/{conversation_id}/activities
  Update activity: {service_url}/v3/conversations/{conversation_id}/activities/{activity_id}
"""
from __future__ import annotations

import logging
import time
import uuid
from abc import ABC, abstractmethod
from collections import deque
from datetime import datetime, timezone
from typing import Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from alto.models.teams import (
    IncomingMessage,
    SentMessage,
    build_anomaly_card,
    build_run_complete_card,
    build_run_started_card,
)

log = logging.getLogger(__name__)

_BOT_TOKEN_URL = (
    "https://login.microsoftonline.com/botframework.com/oauth2/v2.0/token"
)
_SCOPE = "https://api.botframework.com/.default"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class TeamsError(Exception):
    """Base class for all Teams adapter errors."""

class TeamsAuthError(TeamsError):
    """Raised on 401/403 — invalid app credentials."""

class TeamsRateLimitError(TeamsError):
    """Raised when Teams / Bot Framework returns 429."""


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class BaseTeamsClient(ABC):

    @abstractmethod
    def send_text(self, channel_id: str, text: str) -> str:
        """
        Post a plain-text message to a channel.
        Returns the activity_id of the sent message.
        """

    @abstractmethod
    def send_card(self, channel_id: str, card: dict) -> str:
        """
        Post an Adaptive Card to a channel.
        Returns the activity_id of the sent message.
        """

    @abstractmethod
    def update_card(
        self, channel_id: str, activity_id: str, card: dict
    ) -> None:
        """Replace the content of a previously sent card (e.g. progress update)."""

    @abstractmethod
    def get_pending_messages(self, channel_id: str) -> list[IncomingMessage]:
        """
        Return (and clear) any SRE messages received since the last call.
        The orchestrator polls this during the confirmation-wait loop.
        """

    # ------------------------------------------------------------------
    # Shared convenience wrappers
    # ------------------------------------------------------------------

    def post_run_started(
        self,
        channel_id: str,
        run_id: str,
        composition_name: str,
        target_vus: int,
        ramp_minutes: int,
        hold_minutes: int,
        region: str = "",
    ) -> str:
        """Post a 'test started' Adaptive Card and return its activity_id."""
        card = build_run_started_card(
            run_id=run_id,
            composition_name=composition_name,
            target_vus=target_vus,
            ramp_minutes=ramp_minutes,
            hold_minutes=hold_minutes,
            region=region,
        )
        activity_id = self.send_card(channel_id, card)
        log.info("[Teams] Posted run-started card for %s → activity %s", run_id, activity_id)
        return activity_id

    def post_anomaly_alert(
        self,
        channel_id: str,
        run_id: str,
        metric_name: str,
        current_value: float,
        threshold_value: float,
        severity: str,
        unit: str = "",
        snapshot_url: str = "",
    ) -> str:
        """Post an anomaly alert Adaptive Card and return its activity_id."""
        card = build_anomaly_card(
            run_id=run_id,
            metric_name=metric_name,
            current_value=current_value,
            threshold_value=threshold_value,
            severity=severity,
            unit=unit,
            snapshot_url=snapshot_url,
        )
        activity_id = self.send_card(channel_id, card)
        log.info(
            "[Teams] Posted anomaly alert (%s %s) for %s → activity %s",
            severity, metric_name, run_id, activity_id,
        )
        return activity_id

    def post_run_complete(
        self,
        channel_id: str,
        run_id: str,
        composition_name: str,
        duration_minutes: float,
        slo_passed: bool,
        anomaly_count: int,
        critical_count: int,
        report_url: str = "",
    ) -> str:
        """Post a 'test complete' Adaptive Card and return its activity_id."""
        card = build_run_complete_card(
            run_id=run_id,
            composition_name=composition_name,
            duration_minutes=duration_minutes,
            slo_passed=slo_passed,
            anomaly_count=anomaly_count,
            critical_count=critical_count,
            report_url=report_url,
        )
        activity_id = self.send_card(channel_id, card)
        log.info("[Teams] Posted run-complete card for %s → activity %s", run_id, activity_id)
        return activity_id


# ---------------------------------------------------------------------------
# Real Teams client (Azure Bot Framework REST API)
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


class TeamsClient(BaseTeamsClient):
    """
    Real Azure Bot Framework client for proactive Teams messaging.

    Args:
        app_id          : Azure AD application (client) ID of the bot registration.
        app_password    : Client secret for the bot app registration.
        service_url     : Bot Framework service URL
                          e.g. "https://smba.trafficmanager.net/amer/"
        conversation_id : The Teams conversation / channel reference ID.
        timeout         : HTTP timeout in seconds.

    Secrets must be loaded from Azure Key Vault or AWS Secrets Manager —
    never pass plaintext values in production code.
    """

    def __init__(
        self,
        app_id: str,
        app_password: str,
        service_url: str,
        conversation_id: str,
        timeout: int = 30,
    ) -> None:
        self._app_id = app_id
        self._app_password = app_password
        self._service_url = service_url.rstrip("/")
        self._conversation_id = conversation_id
        self._timeout = timeout
        self._session = _build_session()
        self._token: Optional[str] = None
        self._token_expiry: float = 0.0
        self._pending: deque[IncomingMessage] = deque()

    # ------------------------------------------------------------------
    # Token management
    # ------------------------------------------------------------------

    def _ensure_token(self) -> str:
        if self._token and time.monotonic() < self._token_expiry:
            return self._token
        resp = requests.post(
            _BOT_TOKEN_URL,
            data={
                "grant_type":    "client_credentials",
                "client_id":     self._app_id,
                "client_secret": self._app_password,
                "scope":         _SCOPE,
            },
            timeout=self._timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        self._token = data["access_token"]
        # Refresh 60 s before actual expiry
        self._token_expiry = time.monotonic() + data.get("expires_in", 3600) - 60
        return self._token

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self._ensure_token()}",
            "Content-Type": "application/json",
        }

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    def _post_activity(self, body: dict) -> str:
        url = (
            f"{self._service_url}/v3/conversations"
            f"/{self._conversation_id}/activities"
        )
        resp = self._session.post(url, json=body, headers=self._headers(), timeout=self._timeout)
        self._raise(resp)
        return resp.json().get("id", "")

    def _put_activity(self, activity_id: str, body: dict) -> None:
        url = (
            f"{self._service_url}/v3/conversations"
            f"/{self._conversation_id}/activities/{activity_id}"
        )
        resp = self._session.put(url, json=body, headers=self._headers(), timeout=self._timeout)
        self._raise(resp)

    @staticmethod
    def _raise(resp: requests.Response) -> None:
        if resp.status_code in (401, 403):
            raise TeamsAuthError(
                f"Bot Framework returned {resp.status_code}. "
                "Check app_id and app_password."
            )
        if resp.status_code == 429:
            raise TeamsRateLimitError("Bot Framework rate limit hit.")
        resp.raise_for_status()

    # ------------------------------------------------------------------
    # Interface implementation
    # ------------------------------------------------------------------

    def send_text(self, channel_id: str, text: str) -> str:
        body = {
            "type": "message",
            "channelId": channel_id,
            "text": text,
            "textFormat": "plain",
        }
        activity_id = self._post_activity(body)
        log.info("[Teams] Sent text to %s → activity %s", channel_id, activity_id)
        return activity_id

    def send_card(self, channel_id: str, card: dict) -> str:
        body = {
            "type": "message",
            "channelId": channel_id,
            "attachments": [
                {
                    "contentType": "application/vnd.microsoft.card.adaptive",
                    "content": card,
                }
            ],
        }
        activity_id = self._post_activity(body)
        log.info("[Teams] Sent card to %s → activity %s", channel_id, activity_id)
        return activity_id

    def update_card(self, channel_id: str, activity_id: str, card: dict) -> None:
        body = {
            "type": "message",
            "channelId": channel_id,
            "attachments": [
                {
                    "contentType": "application/vnd.microsoft.card.adaptive",
                    "content": card,
                }
            ],
        }
        self._put_activity(activity_id, body)
        log.info("[Teams] Updated card %s in %s", activity_id, channel_id)

    def get_pending_messages(self, channel_id: str) -> list[IncomingMessage]:
        # In production the webhook handler calls on_incoming_activity() as
        # Bot Framework POSTs arrive; here we drain the queue for the channel.
        messages = [m for m in self._pending if m.channel_id == channel_id]
        self._pending = deque(m for m in self._pending if m.channel_id != channel_id)
        return messages

    def on_incoming_activity(self, activity: dict) -> None:
        """
        Called by the bot's webhook handler with the raw Bot Framework activity.
        Enqueues the message so the orchestrator can retrieve it via
        get_pending_messages().
        """
        if activity.get("type") != "message":
            return
        msg = IncomingMessage(
            message_id=activity.get("id", str(uuid.uuid4())),
            user_id=activity.get("from", {}).get("id", ""),
            user_name=activity.get("from", {}).get("name", ""),
            channel_id=activity.get("channelId", ""),
            conversation_id=activity.get("conversation", {}).get("id", ""),
            text=activity.get("text", "").strip(),
        )
        self._pending.append(msg)


# ---------------------------------------------------------------------------
# Mock Teams client
# ---------------------------------------------------------------------------

class TeamsMockClient(BaseTeamsClient):
    """
    In-memory Teams fake — no network calls.

    Use inject_message() to simulate an SRE sending a message, then call
    get_pending_messages() to verify the orchestrator processes it correctly.

    All sent messages are stored in the sent list for test assertions.
    """

    def __init__(self) -> None:
        self._sent: list[SentMessage] = []
        self._pending: deque[IncomingMessage] = deque()
        self._activity_counter = 0

    # ------------------------------------------------------------------
    # Test helpers
    # ------------------------------------------------------------------

    @property
    def sent(self) -> list[SentMessage]:
        """All messages/cards posted by ALTO (read-only view)."""
        return list(self._sent)

    def inject_message(
        self,
        text: str,
        channel_id: str = "mock-channel",
        user_name: str = "SRE Engineer",
        user_id: str = "user-001",
    ) -> IncomingMessage:
        """Simulate an SRE posting a message in Teams."""
        msg = IncomingMessage(
            message_id=f"msg-{uuid.uuid4().hex[:8]}",
            user_id=user_id,
            user_name=user_name,
            channel_id=channel_id,
            conversation_id=f"conv-{channel_id}",
            text=text,
        )
        self._pending.append(msg)
        log.info("[MOCK-Teams] Injected message from %s: %r", user_name, text)
        return msg

    def clear_sent(self) -> None:
        """Reset sent list between test cases."""
        self._sent.clear()

    def _next_activity_id(self) -> str:
        self._activity_counter += 1
        return f"mock-activity-{self._activity_counter:04d}"

    # ------------------------------------------------------------------
    # Interface implementation
    # ------------------------------------------------------------------

    def send_text(self, channel_id: str, text: str) -> str:
        activity_id = self._next_activity_id()
        self._sent.append(SentMessage(
            activity_id=activity_id,
            channel_id=channel_id,
            text=text,
        ))
        log.info("[MOCK-Teams] send_text to %s: %r", channel_id, text)
        return activity_id

    def send_card(self, channel_id: str, card: dict) -> str:
        activity_id = self._next_activity_id()
        title = _card_title(card)
        self._sent.append(SentMessage(
            activity_id=activity_id,
            channel_id=channel_id,
            text=title,
            card=card,
        ))
        log.info("[MOCK-Teams] send_card to %s: %r", channel_id, title)
        return activity_id

    def update_card(self, channel_id: str, activity_id: str, card: dict) -> None:
        # Find the existing sent message and replace its card in-place
        for msg in self._sent:
            if msg.activity_id == activity_id:
                object.__setattr__(msg, "card", card)
                object.__setattr__(msg, "text", _card_title(card))
                return
        # Treat unknown activity_id as a no-op (card may have been cleared)
        log.warning("[MOCK-Teams] update_card: activity %s not found", activity_id)

    def get_pending_messages(self, channel_id: str) -> list[IncomingMessage]:
        messages = [m for m in self._pending if m.channel_id == channel_id]
        self._pending = deque(m for m in self._pending if m.channel_id != channel_id)
        return messages


def _card_title(card: dict) -> str:
    """Extract the first TextBlock text from an Adaptive Card for logging."""
    for block in card.get("body", []):
        if block.get("type") == "TextBlock":
            return block.get("text", "")
    return "(card)"
