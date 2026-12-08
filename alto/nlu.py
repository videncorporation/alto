"""
Natural-language understanding for ALTO.

Two implementations:
  - RegexNlu   : pattern-based parser, no API key required, used in development/CI
  - ClaudeNlu  : Anthropic tool-use, richer understanding of ambiguous phrasing

Factory function make_nlu() selects the right implementation at runtime:
  - If ANTHROPIC_API_KEY is set and the anthropic package is installed → ClaudeNlu
  - Otherwise → RegexNlu
"""
from __future__ import annotations

import logging
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

from alto.models.goreplay import GoReplayMode, GoReplayRequest

log = logging.getLogger(__name__)

# Default profile values used when the SRE instruction does not specify them
DEFAULT_TARGET_VUS    = 100
DEFAULT_RAMP_MINUTES  = 10
DEFAULT_HOLD_MINUTES  = 25

# Known composition name fragments → canonical names (lower-case keys)
_COMPOSITION_ALIASES: dict[str, str] = {
    "checkout":    "Checkout Flow",
    "search":      "Search API",
    "login":       "Login Burst",
    "homepage":    "Homepage",
    "home":        "Homepage",
    "home page":   "Homepage",
}


# ---------------------------------------------------------------------------
# Domain object
# ---------------------------------------------------------------------------

@dataclass
class NluResult:
    """
    Extracted parameters for a CloudTest run.

    Fields map directly to RunRequest / RampProfile.
    confidence is 0.0–1.0: 1.0 for exact keyword matches, lower for inferred.
    """
    composition_name: str
    target_vus: int           = DEFAULT_TARGET_VUS
    ramp_minutes: int         = DEFAULT_RAMP_MINUTES
    hold_minutes: int         = DEFAULT_HOLD_MINUTES
    region: str               = ""
    confidence: float         = 1.0
    raw_text: str             = ""


# ---------------------------------------------------------------------------
# GoReplay NLU result + parser
# ---------------------------------------------------------------------------

@dataclass
class GoReplayNluResult:
    """
    Extracted parameters for a GoReplay session.

    Returned instead of NluResult when the SRE instruction targets GoReplay
    (keywords: "replay", "mirror traffic", "capture traffic", "goreplay").
    """
    request:     GoReplayRequest
    confidence:  float = 1.0
    raw_text:    str   = ""


# Word sets that identify a GoReplay instruction
_GOR_REPLAY_WORDS  = {"replay", "re-play", "playback", "play back"}
_GOR_MIRROR_WORDS  = {"mirror", "shadow", "forward traffic", "duplicate traffic"}
_GOR_CAPTURE_WORDS = {"capture", "record", "sniff"}
_GOR_TRIGGER_WORDS = _GOR_REPLAY_WORDS | _GOR_MIRROR_WORDS | _GOR_CAPTURE_WORDS | {"goreplay", "gor"}

# URL/path filter hints in natural language (maps keyword → regex fragment)
_GOR_URL_HINTS: dict[str, str] = {
    "checkout":  r"/checkout",
    "search":    r"/search",
    "login":     r"/login|/auth",
    "homepage":  r"^/$",
    "api":       r"/api",
}


class GoReplayNlu:
    """
    Pattern-based parser for GoReplay instructions.

    Handles:
      "replay checkout traffic at 2x speed for 30 minutes to staging"
      "mirror production traffic to http://staging.internal for 20 minutes"
      "capture login traffic on port 443 for 15 minutes"
      "replay at 1.5x speed"
    """

    _SPEED_RE    = re.compile(r"(\d+(?:\.\d+)?)\s*[xX×](?:\s*speed)?", re.IGNORECASE)
    _DURATION_RE = re.compile(r"(\d+)\s*min(?:utes?)?", re.IGNORECASE)
    _PORT_RE     = re.compile(r"port\s+(\d+)", re.IGNORECASE)
    _TARGET_RE   = re.compile(
        r"to\s+(https?://[^\s,;]+|[a-zA-Z0-9._-]+(?::\d+)?)",
        re.IGNORECASE,
    )
    _FILE_RE     = re.compile(r"(?:file|from)\s+([^\s,;]+\.gor)", re.IGNORECASE)

    def parse(self, text: str) -> Optional[GoReplayNluResult]:
        lower = text.strip().lower()

        # Check if any GoReplay trigger word is present
        if not any(w in lower for w in _GOR_TRIGGER_WORDS):
            return None

        # Determine mode
        if any(w in lower for w in _GOR_MIRROR_WORDS):
            mode = GoReplayMode.MIRROR
        elif any(w in lower for w in _GOR_CAPTURE_WORDS):
            mode = GoReplayMode.CAPTURE
        else:
            mode = GoReplayMode.REPLAY

        # Replay speed (e.g. "2x", "1.5x speed")
        speed_match = self._SPEED_RE.search(text)
        replay_speed = float(speed_match.group(1)) if speed_match else 1.0

        # Duration (e.g. "30 minutes")
        dur_match = self._DURATION_RE.search(text)
        duration_minutes = int(dur_match.group(1)) if dur_match else 30

        # Target host (e.g. "to http://staging.internal")
        target_match = self._TARGET_RE.search(text)
        target_host = target_match.group(1) if target_match else ""

        # Source port
        port_match = self._PORT_RE.search(text)
        source_port = int(port_match.group(1)) if port_match else 80

        # Input file (REPLAY mode: "from traffic.gor")
        file_match = self._FILE_RE.search(text)
        input_file = file_match.group(1) if file_match else ""

        # URL filter from topic hint
        http_allow_url = ""
        for hint, regex in _GOR_URL_HINTS.items():
            if hint in lower:
                http_allow_url = regex
                break

        # Build a label from the instruction
        label = text.strip()[:80]

        request = GoReplayRequest(
            mode=mode,
            target_host=target_host,
            input_file=input_file,
            source_port=source_port,
            replay_speed=replay_speed,
            duration_minutes=duration_minutes,
            http_allow_url=http_allow_url,
            label=label,
        )

        # Confidence: lower when no target or duration specified
        confidence = 1.0
        if not target_host:
            confidence -= 0.2
        if not dur_match:
            confidence -= 0.1

        return GoReplayNluResult(
            request=request,
            confidence=round(max(0.0, min(1.0, confidence)), 2),
            raw_text=text.strip(),
        )


def is_goreplay_instruction(text: str) -> bool:
    """Quick check: does this instruction target GoReplay rather than CloudTest?"""
    lower = text.lower()
    return any(w in lower for w in _GOR_TRIGGER_WORDS)


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class BaseNlu(ABC):

    @abstractmethod
    def parse(self, text: str) -> Optional[NluResult]:
        """
        Parse an SRE instruction into a NluResult.
        Returns None when no composition can be identified.
        """


# ---------------------------------------------------------------------------
# Regex NLU
# ---------------------------------------------------------------------------

class RegexNlu(BaseNlu):
    """
    Pattern-based parser — no network, no API key.

    Handles common patterns such as:
      "run checkout flow with 500 VUs"
      "execute Search API, 200 users, 30 minute hold"
      "start Login Burst 100 VU 5min ramp 20min hold"
      "run checkout 1000 vus ramp 10 hold 30"
    """

    # Patterns for virtual user count
    _VU_RE = re.compile(
        r"(\d+)\s*(?:virtual\s+users?|v\.?u\.?s?|users?)",
        re.IGNORECASE,
    )
    # Ramp duration
    _RAMP_RE = re.compile(
        r"ramp\s+(\d+)\s*min(?:utes?)?|(\d+)\s*min(?:utes?)?\s+ramp",
        re.IGNORECASE,
    )
    # Hold duration
    _HOLD_RE = re.compile(
        r"hold\s+(\d+)\s*min(?:utes?)?|(\d+)\s*min(?:utes?)?\s+hold",
        re.IGNORECASE,
    )
    # Region hint (us-east, eu-west, ap-southeast, etc.)
    _REGION_RE = re.compile(
        r"\b(us-?east|us-?west|eu-?west|eu-?central|ap-?south(?:east)?)\b",
        re.IGNORECASE,
    )
    # Trigger verbs at the start of an instruction
    _TRIGGER_RE = re.compile(
        r"^\s*(?:run|execute|start|launch|trigger|kick\s+off)\s+",
        re.IGNORECASE,
    )

    def parse(self, text: str) -> Optional[NluResult]:
        raw = text.strip()
        lower = raw.lower()

        # 1. Identify composition name from known aliases
        composition_name: Optional[str] = None
        for alias, canonical in _COMPOSITION_ALIASES.items():
            if alias in lower:
                composition_name = canonical
                break

        if composition_name is None:
            # Fallback: strip trigger verb and use remaining text as name hint
            stripped = self._TRIGGER_RE.sub("", raw).strip()
            # Grab first 3 words as the composition hint
            words = stripped.split()[:3]
            hint = " ".join(words).strip(" ,;:-")
            if hint:
                composition_name = hint.title()
                confidence = 0.4
            else:
                log.debug("RegexNlu: could not identify composition in %r", raw)
                return None
        else:
            confidence = 0.9

        # 2. VU count
        vu_match = self._VU_RE.search(raw)
        target_vus = int(vu_match.group(1)) if vu_match else DEFAULT_TARGET_VUS
        if not vu_match:
            confidence -= 0.1

        # 3. Ramp duration
        ramp_match = self._RAMP_RE.search(raw)
        ramp_minutes = int(next(g for g in ramp_match.groups() if g) ) if ramp_match else DEFAULT_RAMP_MINUTES

        # 4. Hold duration
        hold_match = self._HOLD_RE.search(raw)
        hold_minutes = int(next(g for g in hold_match.groups() if g)) if hold_match else DEFAULT_HOLD_MINUTES

        # 5. Region
        region_match = self._REGION_RE.search(raw)
        region = region_match.group(1).lower() if region_match else ""

        return NluResult(
            composition_name=composition_name,
            target_vus=target_vus,
            ramp_minutes=ramp_minutes,
            hold_minutes=hold_minutes,
            region=region,
            confidence=round(max(0.0, min(1.0, confidence)), 2),
            raw_text=raw,
        )


# ---------------------------------------------------------------------------
# Claude NLU (Anthropic tool use)
# ---------------------------------------------------------------------------

class ClaudeNlu(BaseNlu):
    """
    Claude-powered NLU using Anthropic tool use for parameter extraction.

    Requires:
      - anthropic package: pip install anthropic
      - ANTHROPIC_API_KEY environment variable (or pass api_key directly)

    Falls back to RegexNlu for any single call that fails.
    """

    _TOOL = {
        "name": "extract_run_parameters",
        "description": (
            "Extract Akamai CloudTest load-test run parameters from an SRE instruction. "
            "Return only the fields that are explicitly mentioned."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "composition_name": {
                    "type": "string",
                    "description": "Name of the CloudTest composition to run.",
                },
                "target_vus": {
                    "type": "integer",
                    "description": "Number of virtual users (VUs) to ramp to.",
                },
                "ramp_duration_minutes": {
                    "type": "integer",
                    "description": "Minutes to ramp VUs from 0 to target.",
                },
                "hold_duration_minutes": {
                    "type": "integer",
                    "description": "Minutes to hold at peak VU count.",
                },
                "region": {
                    "type": "string",
                    "description": "CloudTest grid region, e.g. us-east.",
                },
            },
            "required": ["composition_name"],
        },
    }

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-sonnet-4-6",
    ) -> None:
        try:
            import anthropic as _anthropic
            self._client = _anthropic.Anthropic(
                api_key=api_key or os.environ.get("ANTHROPIC_API_KEY", "")
            )
            self._model = model
            self._fallback = RegexNlu()
        except ImportError:
            raise ImportError(
                "ClaudeNlu requires the 'anthropic' package. "
                "Install it with: pip install anthropic"
            )

    def parse(self, text: str) -> Optional[NluResult]:
        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=256,
                tools=[self._TOOL],
                tool_choice={"type": "tool", "name": "extract_run_parameters"},
                messages=[{
                    "role": "user",
                    "content": (
                        "Extract the load test parameters from this SRE instruction. "
                        f"Instruction: {text}"
                    ),
                }],
            )
            for block in response.content:
                if block.type == "tool_use" and block.name == "extract_run_parameters":
                    inp = block.input
                    return NluResult(
                        composition_name=inp["composition_name"],
                        target_vus=inp.get("target_vus", DEFAULT_TARGET_VUS),
                        ramp_minutes=inp.get("ramp_duration_minutes", DEFAULT_RAMP_MINUTES),
                        hold_minutes=inp.get("hold_duration_minutes", DEFAULT_HOLD_MINUTES),
                        region=inp.get("region", ""),
                        confidence=0.95,
                        raw_text=text,
                    )
        except Exception as exc:
            log.warning("ClaudeNlu failed (%s), falling back to RegexNlu", exc)
            return self._fallback.parse(text)
        return self._fallback.parse(text)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_nlu(api_key: Optional[str] = None) -> BaseNlu:
    """
    Return ClaudeNlu when anthropic is installed and an API key is available,
    otherwise return RegexNlu.
    """
    key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
    if key:
        try:
            return ClaudeNlu(api_key=key)
        except (ImportError, Exception) as exc:
            log.info("ClaudeNlu unavailable (%s), using RegexNlu", exc)
    return RegexNlu()
