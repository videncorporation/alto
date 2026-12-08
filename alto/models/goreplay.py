"""
Domain objects for GoReplay traffic generation sessions.

GoReplay (https://goreplay.org) captures and replays real HTTP traffic.
ALTO supports three modes:

  CAPTURE  — record live production traffic to a .gor file on disk
  REPLAY   — replay a previously captured .gor file against a target host
  MIRROR   — forward live traffic to a shadow/staging host in real time

Typical SRE instructions handled by the NLU:
  "replay checkout traffic at 2x speed for 30 minutes"
  "mirror production traffic to staging for 20 minutes"
  "capture login traffic for 15 minutes"
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class GoReplayMode(str, Enum):
    """Traffic generation mode for a GoReplay session."""
    CAPTURE = "CAPTURE"   # record live traffic to a .gor file
    REPLAY  = "REPLAY"    # replay a .gor file to a target host
    MIRROR  = "MIRROR"    # forward live traffic to a shadow host


class GoReplayStatus(str, Enum):
    """Lifecycle states of a GoReplay session."""
    STARTING  = "STARTING"
    RUNNING   = "RUNNING"
    COMPLETED = "COMPLETED"
    STOPPED   = "STOPPED"
    FAILED    = "FAILED"

    @property
    def is_terminal(self) -> bool:
        return self in (
            GoReplayStatus.COMPLETED,
            GoReplayStatus.STOPPED,
            GoReplayStatus.FAILED,
        )

    @property
    def is_active(self) -> bool:
        return self in (GoReplayStatus.STARTING, GoReplayStatus.RUNNING)


@dataclass
class GoReplayRequest:
    """
    Parameters for a GoReplay session submitted via Teams.

    mode              : CAPTURE, REPLAY, or MIRROR
    target_host       : destination for REPLAY/MIRROR (e.g. "http://staging.internal")
    input_file        : .gor file to replay (REPLAY mode only)
    output_file       : file to write captured traffic to (CAPTURE mode only)
    source_interface  : network interface to listen on (CAPTURE/MIRROR)
    source_port       : port filter for capturing traffic
    replay_speed      : 1.0 = real-time; 2.0 = double speed (REPLAY/MIRROR)
    duration_minutes  : how long to run; 0 = run until manually stopped
    http_allow_url    : regex filter applied to request URLs (empty = all)
    http_allow_method : comma-separated list of HTTP methods to capture/replay
    label             : human-readable session label shown in Teams/Confluence
    """
    mode:               GoReplayMode
    target_host:        str           = ""
    input_file:         str           = ""
    output_file:        str           = ""
    source_interface:   str           = "any"
    source_port:        int           = 80
    replay_speed:       float         = 1.0
    duration_minutes:   int           = 30
    http_allow_url:     str           = ""
    http_allow_method:  str           = ""
    label:              str           = ""


@dataclass
class GoReplayStats:
    """Real-time counters from a running GoReplay session."""
    packets_sent:     int   = 0
    packets_received: int   = 0
    errors:           int   = 0
    bytes_sent:       int   = 0    # total bytes replayed
    requests_per_sec: float = 0.0
    error_rate:       float = 0.0  # 0.0 – 1.0


@dataclass
class GoReplaySession:
    """Live state of a GoReplay session returned by the adapter."""
    session_id:   str
    mode:         GoReplayMode
    status:       GoReplayStatus
    target_host:  str
    replay_speed: float
    duration_minutes: int
    started_at:   Optional[datetime]  = None
    ended_at:     Optional[datetime]  = None
    stats:        GoReplayStats       = field(default_factory=GoReplayStats)

    @property
    def elapsed_minutes(self) -> float:
        if self.started_at is None:
            return 0.0
        end = self.ended_at or datetime.now(
            tz=self.started_at.tzinfo
        )
        return (end - self.started_at).total_seconds() / 60
