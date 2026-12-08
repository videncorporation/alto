"""
Teams domain objects used by ALTO.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


class MessageKind(str, Enum):
    COMMAND      = "COMMAND"       # run X, stop, abort
    CONFIRMATION = "CONFIRMATION"  # yes / confirm / proceed
    REJECTION    = "REJECTION"     # no / cancel / hold
    QUESTION     = "QUESTION"      # status? how many VUs?
    CHAT         = "CHAT"          # anything else


# Keywords used to classify incoming SRE messages
_CONFIRM_WORDS  = {"yes", "confirm", "proceed", "go ahead", "go", "ok", "okay", "sure", "do it"}
_REJECT_WORDS   = {"no", "cancel", "hold", "stop", "abort", "halt", "wait", "negative"}
_QUESTION_WORDS = {"?", "status", "how", "what", "when", "where", "which", "who"}


@dataclass
class IncomingMessage:
    """
    A message received from an SRE via the Teams bot.

    message_id      : Teams activity id
    user_id         : AAD object id of the sender
    user_name       : Display name shown in Teams
    channel_id      : Teams channel or chat id
    conversation_id : Bot Framework conversation reference id
    text            : Raw message text (stripped)
    timestamp       : UTC time of receipt
    """
    message_id: str
    user_id: str
    user_name: str
    channel_id: str
    conversation_id: str
    text: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def kind(self) -> MessageKind:
        lower = self.text.strip().lower()
        words = set(lower.split())
        if words & _CONFIRM_WORDS:
            return MessageKind.CONFIRMATION
        if words & _REJECT_WORDS:
            return MessageKind.REJECTION
        if any(q in lower for q in _QUESTION_WORDS):
            return MessageKind.QUESTION
        return MessageKind.COMMAND

    def is_confirmation(self) -> bool:
        return self.kind == MessageKind.CONFIRMATION

    def is_rejection(self) -> bool:
        return self.kind == MessageKind.REJECTION


@dataclass
class SentMessage:
    """
    Record of a message or card ALTO posted to Teams.
    Stored by TeamsMockClient for test assertions.
    """
    activity_id: str
    channel_id: str
    text: str
    card: Optional[dict] = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def is_card(self) -> bool:
        return self.card is not None


def build_run_started_card(
    run_id: str,
    composition_name: str,
    target_vus: int,
    ramp_minutes: int,
    hold_minutes: int,
    region: str = "",
) -> dict:
    """Adaptive Card payload for 'test started' notification."""
    subtitle = f"{target_vus} VUs · ramp {ramp_minutes} min · hold {hold_minutes} min"
    if region:
        subtitle += f" · {region}"
    return {
        "type": "AdaptiveCard",
        "version": "1.4",
        "body": [
            {
                "type": "TextBlock",
                "text": "🚀 Load Test Started",
                "weight": "Bolder",
                "size": "Large",
            },
            {
                "type": "FactSet",
                "facts": [
                    {"title": "Run ID",      "value": run_id},
                    {"title": "Composition", "value": composition_name},
                    {"title": "Profile",     "value": subtitle},
                    {"title": "Status",      "value": "RUNNING"},
                ],
            },
        ],
    }


def build_anomaly_card(
    run_id: str,
    metric_name: str,
    current_value: float,
    threshold_value: float,
    severity: str,
    unit: str = "",
    snapshot_url: str = "",
) -> dict:
    """Adaptive Card payload for an anomaly alert."""
    emoji = "🚨" if severity == "CRITICAL" else "⚠️"
    val = f"{current_value:.1f}{unit}"
    thr = f"{threshold_value:.1f}{unit}"
    facts = [
        {"title": "Run ID",    "value": run_id},
        {"title": "Metric",    "value": metric_name},
        {"title": "Value",     "value": val},
        {"title": "Threshold", "value": thr},
        {"title": "Severity",  "value": severity},
    ]
    body: list[dict] = [
        {
            "type": "TextBlock",
            "text": f"{emoji} Anomaly Detected",
            "weight": "Bolder",
            "size": "Large",
            "color": "Attention" if severity == "CRITICAL" else "Warning",
        },
        {"type": "FactSet", "facts": facts},
    ]
    if snapshot_url:
        body.append({
            "type": "Action.OpenUrl",
            "title": "View in Datadog",
            "url": snapshot_url,
        })
    return {"type": "AdaptiveCard", "version": "1.4", "body": body}


def build_run_complete_card(
    run_id: str,
    composition_name: str,
    duration_minutes: float,
    slo_passed: bool,
    anomaly_count: int,
    critical_count: int,
    report_url: str = "",
) -> dict:
    """Adaptive Card payload for 'test complete' notification."""
    status_emoji = "✅" if slo_passed else "❌"
    slo_label    = "PASSED" if slo_passed else "FAILED"
    color        = "Good" if slo_passed else "Attention"
    anomaly_text = (
        f"{anomaly_count} detected ({critical_count} critical)"
        if anomaly_count
        else "None"
    )
    facts = [
        {"title": "Run ID",      "value": run_id},
        {"title": "Composition", "value": composition_name},
        {"title": "Duration",    "value": f"{duration_minutes:.1f} min"},
        {"title": "SLO",         "value": slo_label},
        {"title": "Anomalies",   "value": anomaly_text},
    ]
    body: list[dict] = [
        {
            "type": "TextBlock",
            "text": f"{status_emoji} Load Test Complete",
            "weight": "Bolder",
            "size": "Large",
            "color": color,
        },
        {"type": "FactSet", "facts": facts},
    ]
    if report_url:
        body.append({
            "type": "Action.OpenUrl",
            "title": "View Confluence Report",
            "url": report_url,
        })
    return {"type": "AdaptiveCard", "version": "1.4", "body": body}
