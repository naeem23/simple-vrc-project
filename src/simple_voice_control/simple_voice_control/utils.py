"""
simple_voice_control/utils.py
──────────────────────────────
Shared data classes, enums, constants, and SNR-aware threshold logic.
Used by voice_pipeline_node, confidence_checker, and command_validator.

Simplified from VRC Group 2 safety_layer/utils.py:
  - Removed: obstacle detection fields, safety_monitor references
  - Kept:    SafetyDecision, RejectionReason, VALID_COMMANDS, OPPOSITE_PAIRS,
             compute_dynamic_threshold, SafetyEvent, SafetyEventLogger

Two command categories:
  MOTION_COMMANDS   — immediate directional controls (forward, left, stop …)
  LOCATION_COMMANDS — destination phrases (go to kitchen, go to room …)
Both are in VALID_COMMANDS so confidence_checker accepts them.
command_validator handles them differently (velocity vs timed sequence).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────────────────────

class SafetyDecision(Enum):
    ACCEPT         = "ACCEPT"
    REQUEST_REPEAT = "REQUEST_REPEAT"
    REJECT         = "REJECT"


class RejectionReason(Enum):
    CONFIDENCE_TOO_LOW     = "CONFIDENCE_TOO_LOW"
    CONFIDENCE_UNCERTAIN   = "CONFIDENCE_UNCERTAIN"   # → REQUEST_REPEAT
    RAPID_DIRECTION_CHANGE = "RAPID_DIRECTION_CHANGE"
    UNKNOWN_COMMAND        = "UNKNOWN_COMMAND"
    NONE                   = "NONE"


# ─────────────────────────────────────────────────────────────────────────────
# Valid commands vocabulary
# ─────────────────────────────────────────────────────────────────────────────

# Immediate directional controls — map to a single /cmd_vel for N seconds
MOTION_COMMANDS = {
    "forward", "go forward",
    "backward", "go backward",
    "left", "turn left",
    "right", "turn right",
    "stop",
}

# Destination phrases — map to a timed movement sequence
# (straight forward for a configured number of seconds)
LOCATION_COMMANDS = {
    "go to kitchen",
    "go to room",
    "go to bedroom",
    "go to corridor",
    "go to hallway",
    "go to office",
}

# Also accept short-form variants Vosk might produce.
# Vosk's small model often drops or adds small words like "the", "a", "to the".
# Add any new variant you see in confidence_checker.jsonl recognized_text here.
LOCATION_COMMAND_ALIASES: dict[str, str] = {
    # kitchen variants
    "kitchen":              "go to kitchen",
    "go kitchen":           "go to kitchen",
    "go to the kitchen":    "go to kitchen",
    "to the kitchen":       "go to kitchen",
    "the kitchen":          "go to kitchen",
    "go the kitchen":       "go to kitchen",

    # room / bedroom variants
    "room":                 "go to room",
    "go room":              "go to room",
    "go to the room":       "go to room",
    "to the room":          "go to room",
    "the room":             "go to room",
    "bedroom":              "go to bedroom",
    "go bedroom":           "go to bedroom",
    "go to the bedroom":    "go to bedroom",
    "the bedroom":          "go to bedroom",

    # corridor / hallway variants
    "corridor":             "go to corridor",
    "go corridor":          "go to corridor",
    "go to the corridor":   "go to corridor",
    "the corridor":         "go to corridor",
    "hallway":              "go to hallway",
    "go hallway":           "go to hallway",
    "go to the hallway":    "go to hallway",
    "the hallway":          "go to hallway",
    "hall":                 "go to hallway",
    "the hall":             "go to hallway",

    # office variants
    "office":               "go to office",
    "go office":            "go to office",
    "go to the office":     "go to office",
    "to the office":        "go to office",
    "the office":           "go to office",
    "go office":        "go to office",
}

# Motion command aliases — what Vosk's small model actually produces
# vs what we expect. Add new variants as you discover them in the logs.
MOTION_COMMAND_ALIASES: dict[str, str] = {
    # turn left variants
    "the left":         "turn left",
    "to left":          "turn left",
    "to the left":      "turn left",
    "go left":          "turn left",
    "go to left":       "turn left",

    # turn right variants
    "the right":        "turn right",
    "to right":         "turn right",
    "to the right":     "turn right",
    "go right":         "turn right",
    "go to right":      "turn right",

    # forward variants
    "go forward":       "forward",
    "move forward":     "forward",
    "go ahead":         "forward",
    "ahead":            "forward",
    "the forward":      "forward",

    # backward variants
    "go backward":      "backward",
    "move backward":    "backward",
    "go back":          "backward",
    "back":             "backward",
    "the backward":     "backward",

    # stop variants
    "please stop":      "stop",
    "halt":             "stop",
    "freeze":           "stop",
}

# Everything confidence_checker will accept — rebuild to include motion aliases
VALID_COMMANDS = (
    MOTION_COMMANDS
    | LOCATION_COMMANDS
    | set(LOCATION_COMMAND_ALIASES.keys())
    | set(MOTION_COMMAND_ALIASES.keys())
)

OPPOSITE_PAIRS = [
    ({"forward", "go forward"}, {"backward", "go backward"}),
    ({"left",   "turn left"},   {"right",    "turn right"}),
]


# ─────────────────────────────────────────────────────────────────────────────
# SNR-aware dynamic threshold
# ─────────────────────────────────────────────────────────────────────────────

def compute_dynamic_threshold(
    base_high: float,
    base_low: float,
    estimated_snr_db: Optional[float],
) -> tuple[float, float]:
    """
    Return (high_threshold, low_threshold) adjusted for estimated SNR.

    Correction formula (from VRC Group 2 Phase 3 results):
      correction = clip( (10 - snr_db) * 0.01, -0.05, +0.15 )
      high = clip( base_high + correction, 0.70, 1.00 )
      low  = clip( base_low  + correction, 0.50, 0.98 )

    Unknown SNR → base thresholds unchanged.
    """
    if estimated_snr_db is None:
        return base_high, base_low

    correction = (10.0 - estimated_snr_db) * 0.01
    correction = max(-0.05, min(0.15, correction))

    high = max(0.70, min(1.00, base_high + correction))
    low  = max(0.50, min(0.98, base_low  + correction))
    return round(high, 3), round(low, 3)


# ─────────────────────────────────────────────────────────────────────────────
# Safety event data class
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SafetyEvent:
    """One structured log entry per voice command processed."""

    # recognition
    recognized_text:  str
    confidence:       float
    audio_file:       Optional[str]   = None

    # thresholds
    base_threshold_high:    float = 0.70
    base_threshold_low:     float = 0.45
    applied_threshold_high: float = 0.70
    applied_threshold_low:  float = 0.45

    # command history
    rapid_direction_change: bool         = False
    previous_command:       Optional[str] = None

    # decision
    decision:         str = SafetyDecision.REJECT.value
    rejection_reason: str = RejectionReason.NONE.value
    final_action:     str = "NONE"

    # timing
    timestamp:             str   = field(default_factory=lambda: datetime.now().isoformat())
    processing_latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# Safety event logger
# ─────────────────────────────────────────────────────────────────────────────

class SafetyEventLogger:
    """
    Appends SafetyEvent records to a JSON-lines file and maintains
    an in-memory buffer for real-time statistics.
    """

    def __init__(self, log_dir: str, session_name: Optional[str] = None):
        os.makedirs(log_dir, exist_ok=True)
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = session_name or f"safety_events_{ts}"
        self.log_path  = os.path.join(log_dir, f"{name}.jsonl")
        self.json_path = os.path.join(log_dir, f"{name}_summary.json")
        self._events: list[SafetyEvent] = []
        self._file = open(self.log_path, "a")

    def log(self, event: SafetyEvent):
        self._events.append(event)
        self._file.write(event.to_json().replace("\n", " ") + "\n")
        self._file.flush()

    def summary(self) -> dict:
        if not self._events:
            return {}
        total    = len(self._events)
        accepted = sum(1 for e in self._events if e.decision == SafetyDecision.ACCEPT.value)
        repeated = sum(1 for e in self._events if e.decision == SafetyDecision.REQUEST_REPEAT.value)
        rejected = sum(1 for e in self._events if e.decision == SafetyDecision.REJECT.value)
        avg_lat  = sum(e.processing_latency_ms for e in self._events) / total
        return {
            "total_commands":  total,
            "accepted":        accepted,
            "request_repeat":  repeated,
            "rejected":        rejected,
            "accept_rate":     round(accepted / total, 3),
            "avg_latency_ms":  round(avg_lat, 2),
        }

    def save_summary(self):
        with open(self.json_path, "w") as f:
            json.dump(self.summary(), f, indent=2)

    def close(self):
        self.save_summary()
        self._file.close()