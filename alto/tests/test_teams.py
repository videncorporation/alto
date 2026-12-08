"""
Tests for the Teams adapter.

All tests run against TeamsMockClient — no network, no Azure credentials required.
"""
from datetime import datetime, timezone

import pytest

from alto.adapters.teams import TeamsMockClient
from alto.models.teams import (
    IncomingMessage,
    MessageKind,
    SentMessage,
    build_anomaly_card,
    build_run_complete_card,
    build_run_started_card,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def client() -> TeamsMockClient:
    return TeamsMockClient()


CHANNEL = "mock-channel"


# ---------------------------------------------------------------------------
# IncomingMessage classification
# ---------------------------------------------------------------------------

class TestMessageKind:

    def _msg(self, text: str) -> IncomingMessage:
        return IncomingMessage(
            message_id="x", user_id="u1", user_name="SRE",
            channel_id=CHANNEL, conversation_id="c1", text=text,
        )

    def test_yes_is_confirmation(self):
        assert self._msg("yes").kind == MessageKind.CONFIRMATION

    def test_confirm_is_confirmation(self):
        assert self._msg("confirm").kind == MessageKind.CONFIRMATION

    def test_ok_is_confirmation(self):
        assert self._msg("ok").kind == MessageKind.CONFIRMATION

    def test_no_is_rejection(self):
        assert self._msg("no").kind == MessageKind.REJECTION

    def test_abort_is_rejection(self):
        assert self._msg("abort").kind == MessageKind.REJECTION

    def test_stop_is_rejection(self):
        assert self._msg("stop").kind == MessageKind.REJECTION

    def test_question_mark_is_question(self):
        assert self._msg("what is the status?").kind == MessageKind.QUESTION

    def test_status_keyword_is_question(self):
        assert self._msg("status").kind == MessageKind.QUESTION

    def test_run_command_is_command(self):
        assert self._msg("run checkout flow with 500 VUs").kind == MessageKind.COMMAND

    def test_is_confirmation_helper(self):
        assert self._msg("go ahead").is_confirmation()

    def test_is_rejection_helper(self):
        assert self._msg("halt").is_rejection()

    def test_case_insensitive_confirm(self):
        assert self._msg("YES").kind == MessageKind.CONFIRMATION


# ---------------------------------------------------------------------------
# send_text
# ---------------------------------------------------------------------------

class TestSendText:

    def test_returns_activity_id(self, client):
        activity_id = client.send_text(CHANNEL, "Hello SRE team")
        assert activity_id.startswith("mock-activity-")

    def test_message_stored_in_sent(self, client):
        client.send_text(CHANNEL, "Test message")
        assert len(client.sent) == 1
        assert client.sent[0].text == "Test message"

    def test_multiple_messages_incrementing_ids(self, client):
        id1 = client.send_text(CHANNEL, "msg 1")
        id2 = client.send_text(CHANNEL, "msg 2")
        assert id1 != id2

    def test_sent_message_has_channel(self, client):
        client.send_text(CHANNEL, "hi")
        assert client.sent[0].channel_id == CHANNEL

    def test_sent_text_message_is_not_card(self, client):
        client.send_text(CHANNEL, "plain text")
        assert not client.sent[0].is_card


# ---------------------------------------------------------------------------
# send_card
# ---------------------------------------------------------------------------

class TestSendCard:

    def _card(self) -> dict:
        return build_run_started_card(
            run_id="r-001",
            composition_name="Checkout",
            target_vus=500,
            ramp_minutes=10,
            hold_minutes=25,
        )

    def test_returns_activity_id(self, client):
        activity_id = client.send_card(CHANNEL, self._card())
        assert activity_id.startswith("mock-activity-")

    def test_card_stored_in_sent(self, client):
        client.send_card(CHANNEL, self._card())
        assert client.sent[0].is_card

    def test_card_content_preserved(self, client):
        card = self._card()
        client.send_card(CHANNEL, card)
        assert client.sent[0].card == card


# ---------------------------------------------------------------------------
# update_card
# ---------------------------------------------------------------------------

class TestUpdateCard:

    def test_update_replaces_card(self, client):
        original = build_run_started_card("r-001", "Checkout", 500, 10, 25)
        activity_id = client.send_card(CHANNEL, original)
        updated = build_run_complete_card(
            "r-001", "Checkout", 35.0, True, 0, 0
        )
        client.update_card(CHANNEL, activity_id, updated)
        assert client.sent[0].card == updated

    def test_update_unknown_activity_id_does_not_raise(self, client):
        card = build_run_started_card("r-001", "Checkout", 500, 10, 25)
        client.update_card(CHANNEL, "nonexistent", card)  # should not raise


# ---------------------------------------------------------------------------
# inject_message / get_pending_messages
# ---------------------------------------------------------------------------

class TestIncomingMessages:

    def test_inject_then_retrieve(self, client):
        client.inject_message("run checkout 500 VUs", channel_id=CHANNEL)
        msgs = client.get_pending_messages(CHANNEL)
        assert len(msgs) == 1
        assert msgs[0].text == "run checkout 500 VUs"

    def test_retrieved_messages_are_cleared(self, client):
        client.inject_message("run checkout 500 VUs", channel_id=CHANNEL)
        client.get_pending_messages(CHANNEL)
        assert client.get_pending_messages(CHANNEL) == []

    def test_messages_per_channel_isolated(self, client):
        client.inject_message("run A", channel_id="chan-1")
        client.inject_message("run B", channel_id="chan-2")
        assert len(client.get_pending_messages("chan-1")) == 1
        assert len(client.get_pending_messages("chan-2")) == 1

    def test_inject_returns_incoming_message(self, client):
        msg = client.inject_message("confirm", channel_id=CHANNEL)
        assert isinstance(msg, IncomingMessage)
        assert msg.is_confirmation()

    def test_empty_pending_returns_empty_list(self, client):
        assert client.get_pending_messages(CHANNEL) == []


# ---------------------------------------------------------------------------
# Convenience wrappers
# ---------------------------------------------------------------------------

class TestConvenienceWrappers:

    def test_post_run_started_sends_card(self, client):
        client.post_run_started(
            channel_id=CHANNEL,
            run_id="r-001",
            composition_name="Checkout Flow",
            target_vus=500,
            ramp_minutes=10,
            hold_minutes=25,
        )
        assert len(client.sent) == 1
        assert client.sent[0].is_card

    def test_post_run_started_card_contains_run_id(self, client):
        client.post_run_started(CHANNEL, "r-002", "Login Burst", 200, 5, 20)
        card = client.sent[0].card
        facts = card["body"][1]["facts"]
        values = {f["title"]: f["value"] for f in facts}
        assert values["Run ID"] == "r-002"
        assert values["Composition"] == "Login Burst"

    def test_post_anomaly_alert_sends_card(self, client):
        client.post_anomaly_alert(
            channel_id=CHANNEL,
            run_id="r-001",
            metric_name="p99 latency",
            current_value=1840.0,
            threshold_value=1000.0,
            severity="CRITICAL",
            unit="ms",
        )
        assert client.sent[0].is_card

    def test_post_anomaly_alert_critical_color(self, client):
        client.post_anomaly_alert(
            CHANNEL, "r-001", "p99 latency", 1840.0, 1000.0, "CRITICAL", "ms"
        )
        header = client.sent[0].card["body"][0]
        assert header["color"] == "Attention"

    def test_post_anomaly_alert_warning_color(self, client):
        client.post_anomaly_alert(
            CHANNEL, "r-001", "p50 latency", 580.0, 400.0, "WARNING", "ms"
        )
        header = client.sent[0].card["body"][0]
        assert header["color"] == "Warning"

    def test_post_run_complete_slo_pass(self, client):
        client.post_run_complete(
            CHANNEL, "r-001", "Checkout", 35.0, slo_passed=True,
            anomaly_count=0, critical_count=0,
        )
        header = client.sent[0].card["body"][0]
        assert "✅" in header["text"]
        assert header["color"] == "Good"

    def test_post_run_complete_slo_fail(self, client):
        client.post_run_complete(
            CHANNEL, "r-001", "Checkout", 35.0, slo_passed=False,
            anomaly_count=3, critical_count=2,
        )
        header = client.sent[0].card["body"][0]
        assert "❌" in header["text"]
        assert header["color"] == "Attention"

    def test_post_run_complete_anomaly_summary(self, client):
        client.post_run_complete(
            CHANNEL, "r-001", "Checkout", 35.0, False, 3, 2
        )
        facts = client.sent[0].card["body"][1]["facts"]
        values = {f["title"]: f["value"] for f in facts}
        assert "3 detected" in values["Anomalies"]
        assert "2 critical" in values["Anomalies"]


# ---------------------------------------------------------------------------
# Card builder helpers
# ---------------------------------------------------------------------------

class TestCardBuilders:

    def test_run_started_card_structure(self):
        card = build_run_started_card("r-1", "Search API", 300, 8, 20, region="us-east")
        assert card["type"] == "AdaptiveCard"
        assert card["version"] == "1.4"
        # FactSet profile includes region
        profile = {f["title"]: f["value"] for f in card["body"][1]["facts"]}
        assert "us-east" in profile["Profile"]

    def test_anomaly_card_contains_snapshot_url(self):
        card = build_anomaly_card(
            "r-1", "error rate", 0.024, 0.02, "CRITICAL", "%",
            snapshot_url="https://mock.datadoghq.com/snap"
        )
        # Last body element should be the OpenUrl action
        url_block = card["body"][-1]
        assert url_block["url"] == "https://mock.datadoghq.com/snap"

    def test_anomaly_card_no_url_omits_action(self):
        card = build_anomaly_card("r-1", "cpu", 88.0, 85.0, "CRITICAL", "%")
        for block in card["body"]:
            assert block.get("type") != "Action.OpenUrl"

    def test_run_complete_card_no_anomalies(self):
        card = build_run_complete_card("r-1", "Checkout", 35.0, True, 0, 0)
        facts = {f["title"]: f["value"] for f in card["body"][1]["facts"]}
        assert facts["Anomalies"] == "None"

    def test_run_complete_card_report_url(self):
        card = build_run_complete_card(
            "r-1", "Checkout", 35.0, True, 0, 0,
            report_url="https://confluence.example.com/report"
        )
        url_block = card["body"][-1]
        assert url_block["url"] == "https://confluence.example.com/report"
