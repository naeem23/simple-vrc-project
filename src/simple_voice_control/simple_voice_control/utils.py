"""
simple_voice_control/utils.py
──────────────────────────────
Shared constants, enums, and data structures.
Used by voice_pipeline_node, confidence_checker, and command_validator.

Two command categories:
  MOTION_COMMANDS   — immediate directional controls (forward, left, stop …)
  LOCATION_COMMANDS — destination phrases (go to kitchen, go to room …)
Both are in VALID_COMMANDS so the safety gate accepts them.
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
    # kept
    CONFIDENCE_TOO_LOW   = "CONFIDENCE_TOO_LOW"
    CONFIDENCE_UNCERTAIN = "CONFIDENCE_UNCERTAIN"    # → REQUEST_REPEAT
    UNKNOWN_COMMAND      = "UNKNOWN_COMMAND"
    NONE                 = "NONE"
    # new — replaces RAPID_DIRECTION_CHANGE from parent project
    PHONETIC_AMBIGUITY   = "PHONETIC_AMBIGUITY"      # Rule 1: too similar to another command
    MOTION_WITHOUT_STOP  = "MOTION_WITHOUT_STOP"     # Rule 2: robot moving, no stop first
    COMMAND_FLOOD        = "COMMAND_FLOOD"           # Rule 3: too many commands too fast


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

# OPPOSITE_PAIRS removed — replaced by Rule 2 (velocity escalation lock)
# in confidence_checker.py which tracks actual robot motion state.


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline event record
# Captures all three system layers in one entry per voice command:
#   - Audio enhancement info  (Segment 1 — bandpass/spectral_sub/wiener/rms)
#   - Safety gate decision    (Segment 2 — 3 rules)
#   - Command outcome
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SafetyEvent:
    """
    One log record per voice command that enters the pipeline.

    Fields are grouped into four sections:
      [1] audio      — what came in and how it was enhanced
      [2] recognition — what Vosk produced
      [3] safety     — which rule evaluated it and why
      [4] outcome    — final decision and timing
    """

    # ── [1] Audio ─────────────────────────────────────────────────────────
    audio_file:          Optional[str] = None
    enhancement_stages:  list          = field(default_factory=list)
    # e.g. ["bandpass", "spectral_sub", "wiener", "rms_norm"]
    enhancement_count:   int           = 0
    # 0 = no enhancement,  4 = full pipeline

    # ── [2] Recognition ───────────────────────────────────────────────────
    recognized_text:     str           = ""
    confidence:          float         = 0.0
    confidence_band:     str           = "UNKNOWN"
    # "HIGH" >= thresh_high, "MID" in [low, high), "LOW" < thresh_low

    # ── [3] Safety gate ───────────────────────────────────────────────────
    rule_triggered:      str           = "none"
    # "none" | "confidence" | "rule1_ambiguous" | "rule1_no_match"
    # | "rule2_motion_lock" | "rule3_flood_triggered" | "rule3_flood_cooldown"
    robot_motion_state:  str           = "still"
    # motion state of robot at time of evaluation
    flood_count:         int           = 0
    # number of commands in the current flood-detection window
    rejection_reason:    str           = RejectionReason.NONE.value

    # ── [4] Outcome ───────────────────────────────────────────────────────
    decision:            str           = SafetyDecision.REJECT.value
    final_action:        str           = "NONE"
    # the canonical command sent to robot, or "NONE" if not executed
    processing_latency_ms: float       = 0.0
    timestamp:           str           = field(
        default_factory=lambda: datetime.now().isoformat(timespec="milliseconds")
    )

    # kept for backward compat — confidence_checker still passes these
    base_threshold_high:    float = 0.70
    base_threshold_low:     float = 0.45
    applied_threshold_high: float = 0.70
    applied_threshold_low:  float = 0.45

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline event logger
# New log filenames and summary structure — not present in parent project.
# ─────────────────────────────────────────────────────────────────────────────

class SafetyEventLogger:
    """
    Writes one JSON record per line to vrc_pipeline_events_<ts>.jsonl
    and produces vrc_session_report_<ts>.json on close.

    The session report groups stats by:
      - decision outcome  (accepted / repeat / rejected)
      - rejection rule    (which of the 3 safety rules fired)
      - enhancement usage (how many stages were active per command)
    """

    def __init__(self, log_dir: str, session_name: Optional[str] = None):
        os.makedirs(log_dir, exist_ok=True)
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = session_name or f"vrc_pipeline_events_{ts}"
        self.log_path    = os.path.join(log_dir, f"{name}.jsonl")
        self.report_path = os.path.join(log_dir, f"vrc_session_report_{ts}.json")
        self._records: list[dict] = []
        self._file = open(self.log_path, "a")

    def log(self, event: SafetyEvent, extra: Optional[dict] = None):
        """
        Write one record.  extra{} merges on top of the event dict —
        used by confidence_checker to attach rule_triggered, robot_motion_state,
        flood_count without modifying the SafetyEvent dataclass signature.
        """
        record = event.to_dict()
        if extra:
            record.update(extra)
        self._records.append(record)
        self._file.write(json.dumps(record) + "\n")
        self._file.flush()

    # ── Session report ────────────────────────────────────────────────────

    def _build_report(self) -> dict:
        if not self._records:
            return {}

        total    = len(self._records)
        accepted = [r for r in self._records if r["decision"] == SafetyDecision.ACCEPT.value]
        repeated = [r for r in self._records if r["decision"] == SafetyDecision.REQUEST_REPEAT.value]
        rejected = [r for r in self._records if r["decision"] == SafetyDecision.REJECT.value]

        avg_lat  = sum(r["processing_latency_ms"] for r in self._records) / total

        # Rejection breakdown by rule
        rule_counts: dict[str, int] = {}
        for r in rejected + repeated:
            rule = r.get("rule_triggered", "unknown")
            rule_counts[rule] = rule_counts.get(rule, 0) + 1

        # Enhancement usage breakdown
        enh_totals: dict[str, int] = {}
        for r in self._records:
            for stage in r.get("enhancement_stages", []):
                enh_totals[stage] = enh_totals.get(stage, 0) + 1

        # Confidence band distribution
        band_counts: dict[str, int] = {}
        for r in self._records:
            band = r.get("confidence_band", "UNKNOWN")
            band_counts[band] = band_counts.get(band, 0) + 1

        # Commands executed — what actually reached the robot
        executed_commands: dict[str, int] = {}
        for r in accepted:
            cmd = r.get("final_action", "NONE")
            if cmd and cmd != "NONE":
                executed_commands[cmd] = executed_commands.get(cmd, 0) + 1

        return {
            "session_summary": {
                "total_commands":    total,
                "accepted":          len(accepted),
                "repeat_requested":  len(repeated),
                "rejected":          len(rejected),
                "accept_rate":       round(len(accepted) / total, 3),
                "avg_latency_ms":    round(avg_lat, 2),
            },
            "rejection_breakdown": {
                "by_rule": rule_counts,
            },
            "confidence_distribution": band_counts,
            "enhancement_usage": {
                "stages_applied_counts": enh_totals,
            },
            "executed_commands": executed_commands,
            "log_file": os.path.basename(self.log_path),
        }

    def save_report(self):
        with open(self.report_path, "w") as f:
            json.dump(self._build_report(), f, indent=2)

    def close(self):
        self.save_report()
        self._file.close()