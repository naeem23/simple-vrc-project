#!/usr/bin/env python3
"""
simple_voice_control/confidence_checker.py
───────────────────────────────────────────
ROS 2 Node — Voice Command Safety Gate.

This safety layer is completely independent from the parent project (VRC Group 2).
The parent used: confidence threshold + rapid direction change check.
This implementation uses three entirely different rules:

  Rule 1 — Phonetic Ambiguity Guard
    Uses character-level similarity (difflib SequenceMatcher) to compare
    the recognised text against every valid command. If the best-matching
    command scores above a minimum threshold BUT the gap between the best
    and second-best match is too small, the recognition is considered
    ambiguous — the two commands sound too alike to trust. The command is
    held for repeat rather than executed.
    Example: Vosk hears "let" → matches "left" (0.86) and "turn left" (0.50).
             Gap = 0.36 which is wide → accepted.
             Vosk hears "right" → matches "right" (1.0) and "turn right" (0.83).
             Gap = 0.17 which is wide → accepted.
             Vosk hears "for word" → matches "forward" (0.80) and "go forward" (0.74).
             Gap = 0.06 which is narrow → AMBIGUOUS → repeat request.

  Rule 2 — Velocity Escalation Lock
    Tracks the last command that was actually executed (approved) and the
    current assumed robot motion state. If the robot is currently moving
    (any non-stop motion command was last approved) and a new motion command
    arrives that is NOT "stop", the command is blocked. The user must say
    "stop" first before changing direction or speed. This prevents abrupt
    uncontrolled direction reversals entirely — not just opposite pairs as
    the parent did, but ANY motion-to-motion transition without a stop.
    Location commands (go to kitchen etc.) are exempt — they always start
    from a stationary state as enforced by command_validator's nav lock.

  Rule 3 — Command Flood Guard
    Maintains a rolling time window of recent command arrivals. If more
    than max_commands_per_window commands arrive within flood_window_sec,
    the system enters a cooldown period of cooldown_sec during which all
    commands are rejected. This protects against noise bursts, accidentally
    dropped duplicate WAV files, or a malfunctioning audio source flooding
    the pipeline.

Subscribes to:
  /voice/raw_result          (std_msgs/String)  JSON from voice_pipeline_node
  /voice/navigation_status   (std_msgs/String)  to reset motion state after nav

Publishes to:
  /safety/approved_commands  (std_msgs/String)  ACCEPT  → command_validator
  /safety/repeat_request     (std_msgs/String)  REPEAT  → command_validator
  /safety/rejected_commands  (std_msgs/String)  REJECT  → command_validator
  /safety/gate_decision      (std_msgs/String)  full decision record (JSON)

Parameters (params.yaml, under confidence_checker:):
  confidence_threshold_high    float  default 0.70
  confidence_threshold_low     float  default 0.45
  enable_repeat_request        bool   default true

  # Rule 1
  ambiguity_min_score          float  default 0.65  — ignore matches below this
  ambiguity_gap_threshold      float  default 0.15  — gap < this = ambiguous

  # Rule 2
  enable_motion_lock           bool   default true

  # Rule 3
  flood_window_sec             float  default 10.0
  max_commands_per_window      int    default 6
  cooldown_sec                 float  default 3.0

  log_dir                      str    default /root/simple_vrc_ws/logs
"""

import json
import time
from collections import deque
from difflib import SequenceMatcher

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from simple_voice_control.utils import (
    VALID_COMMANDS,
    MOTION_COMMANDS,
    LOCATION_COMMANDS,
    LOCATION_COMMAND_ALIASES,
    MOTION_COMMAND_ALIASES,
    SafetyDecision,
    RejectionReason,
    SafetyEvent,
    SafetyEventLogger,
)

# Commands that put the robot into a moving state
_MOVING_COMMANDS = {
    "forward", "go forward",
    "backward", "go backward",
    "left", "turn left",
    "right", "turn right",
}


class SafetyGate(Node):
    """
    Completely rewritten safety gate — no logic shared with parent project.
    Three independent rules gate every incoming voice recognition result.
    """

    def __init__(self):
        super().__init__("confidence_checker")

        # ── parameters ────────────────────────────────────────────────────
        self.declare_parameter("confidence_threshold_high",  0.70)
        self.declare_parameter("confidence_threshold_low",   0.45)
        self.declare_parameter("enable_repeat_request",      True)
        self.declare_parameter("ambiguity_min_score",        0.65)
        self.declare_parameter("ambiguity_gap_threshold",    0.15)
        self.declare_parameter("enable_motion_lock",         True)
        self.declare_parameter("flood_window_sec",           10.0)
        self.declare_parameter("max_commands_per_window",    6)
        self.declare_parameter("cooldown_sec",               3.0)
        self.declare_parameter("log_dir", "/root/simple_vrc_ws/logs")

        self.thresh_high      = self.get_parameter("confidence_threshold_high").value
        self.thresh_low       = self.get_parameter("confidence_threshold_low").value
        self.enable_repeat    = self.get_parameter("enable_repeat_request").value
        self.amb_min_score    = self.get_parameter("ambiguity_min_score").value
        self.amb_gap          = self.get_parameter("ambiguity_gap_threshold").value
        self.motion_lock_on   = self.get_parameter("enable_motion_lock").value
        self.flood_window     = self.get_parameter("flood_window_sec").value
        self.max_per_window   = self.get_parameter("max_commands_per_window").value
        self.cooldown_sec     = self.get_parameter("cooldown_sec").value
        self.log_dir          = self.get_parameter("log_dir").value

        # ── publishers ────────────────────────────────────────────────────
        self.pub_approved = self.create_publisher(String, "/safety/approved_commands", 10)
        self.pub_repeat   = self.create_publisher(String, "/safety/repeat_request",    10)
        self.pub_rejected = self.create_publisher(String, "/safety/rejected_commands", 10)
        self.pub_decision = self.create_publisher(String, "/safety/gate_decision",     10)

        # ── subscribers ───────────────────────────────────────────────────
        self.create_subscription(
            String, "/voice/raw_result", self._on_voice_result, 10
        )
        self.create_subscription(
            String, "/voice/navigation_status", self._on_nav_status, 10
        )

        # ── Rule 2 state: track robot motion ─────────────────────────────
        # Stores the last *approved* command. "stop" or "" = robot is still.
        self._robot_motion_state: str = ""

        # ── Rule 3 state: flood detection ────────────────────────────────
        self._cmd_timestamps: deque = deque()
        self._cooldown_until: float = 0.0

        # ── logger ────────────────────────────────────────────────────────
        self.logger = SafetyEventLogger(self.log_dir)

        self.get_logger().info("=" * 58)
        self.get_logger().info("  Safety Gate — 3-Rule Voice Command Filter")
        self.get_logger().info("=" * 58)
        self.get_logger().info(f"  Confidence:   high={self.thresh_high}  low={self.thresh_low}")
        self.get_logger().info(f"  Rule 1 — Phonetic ambiguity guard ON")
        self.get_logger().info(f"    min_score={self.amb_min_score}  gap_threshold={self.amb_gap}")
        self.get_logger().info(
            f"  Rule 2 — Motion lock: {'ON' if self.motion_lock_on else 'OFF'}"
        )
        self.get_logger().info(
            f"  Rule 3 — Flood guard: "
            f"max={self.max_per_window} in {self.flood_window}s  "
            f"cooldown={self.cooldown_sec}s"
        )
        self.get_logger().info("=" * 58)

    # ─────────────────────────────────────────────────────────────────────
    # Main callback
    # ─────────────────────────────────────────────────────────────────────

    def _on_voice_result(self, msg: String):
        t_start = time.perf_counter()
        now     = time.time()

        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            data = {"text": msg.data.strip(), "confidence": 0.0}

        raw_text   = data.get("text", "").strip().lower()
        confidence = float(data.get("confidence", 0.0))
        filename   = data.get("filename", None)

        # Resolve aliases before any rule check
        text = LOCATION_COMMAND_ALIASES.get(
            raw_text, MOTION_COMMAND_ALIASES.get(raw_text, raw_text)
        )

        decision         = SafetyDecision.REJECT
        rejection_reason = RejectionReason.NONE
        rule_triggered   = "none"

        # ── Confidence check (prerequisite — runs before the 3 rules) ────
        if confidence < self.thresh_low:
            decision         = SafetyDecision.REJECT
            rejection_reason = RejectionReason.CONFIDENCE_TOO_LOW
            rule_triggered   = "confidence"

        elif confidence < self.thresh_high and self.enable_repeat:
            decision         = SafetyDecision.REQUEST_REPEAT
            rejection_reason = RejectionReason.CONFIDENCE_UNCERTAIN
            rule_triggered   = "confidence"

        elif text not in VALID_COMMANDS and text != "":
            decision         = SafetyDecision.REJECT
            rejection_reason = RejectionReason.UNKNOWN_COMMAND
            rule_triggered   = "confidence"

        else:
            # Confidence is acceptable — now apply the 3 new rules in order
            decision, rejection_reason, rule_triggered = self._apply_rules(
                text, confidence, now
            )

        # ── Update Rule 3 timestamp window (always, even rejected) ───────
        self._cmd_timestamps.append(now)
        self._purge_old_timestamps(now)

        # ── Update motion state only on ACCEPT ───────────────────────────
        if decision == SafetyDecision.ACCEPT:
            self._update_motion_state(text)

        # ── Build and log event ───────────────────────────────────────────
        latency_ms = (time.perf_counter() - t_start) * 1000
        # Determine confidence band for log
        if confidence >= self.thresh_high:
            conf_band = "HIGH"
        elif confidence >= self.thresh_low:
            conf_band = "MID"
        else:
            conf_band = "LOW"

        # Pull enhancement info out of the raw_result payload if present
        enh_info   = data.get("enhancement_info", {})
        enh_stages = enh_info.get("stages_applied", [])
        enh_count  = enh_info.get("stage_count", 0)

        event = SafetyEvent(
            # [1] audio
            audio_file          = filename,
            enhancement_stages  = enh_stages,
            enhancement_count   = enh_count,
            # [2] recognition
            recognized_text     = f"{raw_text} → {text}" if raw_text != text else text,
            confidence          = confidence,
            confidence_band     = conf_band,
            # [3] safety — filled via extra below
            rule_triggered      = rule_triggered,
            robot_motion_state  = self._robot_motion_state or "still",
            flood_count         = len(self._cmd_timestamps),
            rejection_reason    = rejection_reason.value,
            # [4] outcome
            decision            = decision.value,
            final_action        = text if decision == SafetyDecision.ACCEPT else "NONE",
            processing_latency_ms = latency_ms,
            base_threshold_high = self.thresh_high,
            base_threshold_low  = self.thresh_low,
            applied_threshold_high = self.thresh_high,
            applied_threshold_low  = self.thresh_low,
        )
        self.logger.log(event)

        # ── Publish decision record ───────────────────────────────────────
        decision_payload = event.to_dict()
        self.pub_decision.publish(String(data=json.dumps(decision_payload)))

        # ── Route to downstream topic ─────────────────────────────────────
        if decision == SafetyDecision.ACCEPT:
            self.pub_approved.publish(String(data=json.dumps({
                "command":    text,
                "confidence": confidence,
            })))
            self.get_logger().info(
                f"ACCEPT  '{text}' | conf={confidence:.3f} | rule=passed"
            )

        elif decision == SafetyDecision.REQUEST_REPEAT:
            self.pub_repeat.publish(String(data=json.dumps({
                "command":    text,
                "confidence": confidence,
                "reason":     rejection_reason.value,
            })))
            self.get_logger().warn(
                f"REPEAT  '{text}' | conf={confidence:.3f} | "
                f"reason={rejection_reason.value}"
            )

        else:
            self.pub_rejected.publish(String(data=json.dumps({
                "command":    text,
                "confidence": confidence,
                "reason":     rejection_reason.value,
            })))
            self.get_logger().warn(
                f"REJECT  '{text}' | conf={confidence:.3f} | "
                f"reason={rejection_reason.value} | rule={rule_triggered}"
            )

    # ─────────────────────────────────────────────────────────────────────
    # Three safety rules
    # ─────────────────────────────────────────────────────────────────────

    def _apply_rules(self, text: str, confidence: float,
                     now: float) -> tuple:
        """
        Apply Rules 1, 2, 3 in order.
        Returns (SafetyDecision, RejectionReason, rule_name_str).
        """

        # ── Rule 3 first — if in cooldown, reject immediately ─────────────
        if now < self._cooldown_until:
            remaining = self._cooldown_until - now
            self.get_logger().warn(
                f"Rule 3: FLOOD COOLDOWN active — {remaining:.1f}s remaining"
            )
            return (
                SafetyDecision.REJECT,
                RejectionReason.COMMAND_FLOOD,
                "rule3_flood_cooldown",
            )

        # Check if this command tips us into flood territory
        self._purge_old_timestamps(now)
        if len(self._cmd_timestamps) >= self.max_per_window:
            self._cooldown_until = now + self.cooldown_sec
            self.get_logger().warn(
                f"Rule 3: FLOOD DETECTED — {len(self._cmd_timestamps)} commands "
                f"in {self.flood_window}s. Cooldown {self.cooldown_sec}s."
            )
            return (
                SafetyDecision.REJECT,
                RejectionReason.COMMAND_FLOOD,
                "rule3_flood_triggered",
            )

        # ── Rule 1 — Phonetic ambiguity guard ─────────────────────────────
        best_score, second_score, best_match = self._phonetic_scores(text)

        if best_score < self.amb_min_score:
            # Recognised text doesn't resemble any valid command closely enough
            return (
                SafetyDecision.REJECT,
                RejectionReason.UNKNOWN_COMMAND,
                "rule1_no_match",
            )

        gap = best_score - second_score
        if gap < self.amb_gap:
            # Too close to two different commands — ambiguous
            self.get_logger().warn(
                f"Rule 1: AMBIGUOUS — '{text}' matches '{best_match}' "
                f"(score={best_score:.2f}) with gap={gap:.2f} < {self.amb_gap}"
            )
            if self.enable_repeat:
                return (
                    SafetyDecision.REQUEST_REPEAT,
                    RejectionReason.PHONETIC_AMBIGUITY,
                    "rule1_ambiguous",
                )
            else:
                return (
                    SafetyDecision.REJECT,
                    RejectionReason.PHONETIC_AMBIGUITY,
                    "rule1_ambiguous",
                )

        # ── Rule 2 — Velocity escalation lock ─────────────────────────────
        if self.motion_lock_on and text in MOTION_COMMANDS and text != "stop":
            if self._robot_motion_state in _MOVING_COMMANDS:
                self.get_logger().warn(
                    f"Rule 2: MOTION LOCK — robot is moving "
                    f"(last={self._robot_motion_state!r}), "
                    f"must say 'stop' before '{text}'"
                )
                return (
                    SafetyDecision.REJECT,
                    RejectionReason.MOTION_WITHOUT_STOP,
                    "rule2_motion_lock",
                )

        # ── All rules passed ──────────────────────────────────────────────
        return (SafetyDecision.ACCEPT, RejectionReason.NONE, "none")

    # ─────────────────────────────────────────────────────────────────────
    # Rule 1 helper — phonetic similarity scoring
    # ─────────────────────────────────────────────────────────────────────

    def _phonetic_scores(self, text: str) -> tuple:
        """
        Compare text against every canonical valid command using
        SequenceMatcher (character-level edit distance ratio).

        Returns (best_score, second_best_score, best_matching_command).
        Only canonical commands are compared — not aliases — to avoid
        inflating the score pool with near-duplicate entries.
        """
        canonical = list(MOTION_COMMANDS | LOCATION_COMMANDS)
        scores = sorted(
            [(SequenceMatcher(None, text, cmd).ratio(), cmd) for cmd in canonical],
            reverse=True
        )
        best_score   = scores[0][0] if scores else 0.0
        best_match   = scores[0][1] if scores else ""
        second_score = scores[1][0] if len(scores) > 1 else 0.0
        return best_score, second_score, best_match

    # ─────────────────────────────────────────────────────────────────────
    # Rule 2 helper — motion state tracking
    # ─────────────────────────────────────────────────────────────────────

    def _update_motion_state(self, command: str):
        """Update assumed robot state after a command is approved."""
        if command == "stop":
            self._robot_motion_state = ""
        elif command in LOCATION_COMMANDS:
            # Navigation commands manage their own start/stop via command_validator.
            # After navigation starts we treat robot as still from safety gate's
            # perspective — the nav lock in command_validator handles the rest.
            self._robot_motion_state = ""
        elif command in _MOVING_COMMANDS:
            self._robot_motion_state = command
        # location aliases handled above via canonical resolution

    # ─────────────────────────────────────────────────────────────────────
    # Rule 3 helper — timestamp window management
    # ─────────────────────────────────────────────────────────────────────

    def _purge_old_timestamps(self, now: float):
        """Remove timestamps older than flood_window_sec from the deque."""
        while self._cmd_timestamps and \
              now - self._cmd_timestamps[0] > self.flood_window:
            self._cmd_timestamps.popleft()

    # ─────────────────────────────────────────────────────────────────────
    # Navigation status subscriber — resets motion state after nav arrival
    # ─────────────────────────────────────────────────────────────────────

    def _on_nav_status(self, msg: String):
        """
        When command_validator reports ARRIVED, the robot has stopped.
        Reset motion state so the next motion command is not blocked.
        """
        try:
            data = json.loads(msg.data)
            if data.get("event") == "ARRIVED":
                self._robot_motion_state = ""
                self.get_logger().info(
                    f"Motion state reset after navigation to "
                    f"{data.get('destination', '?')}"
                )
        except Exception:
            pass

    # ─────────────────────────────────────────────────────────────────────
    # Shutdown
    # ─────────────────────────────────────────────────────────────────────

    def destroy_node(self):
        self.logger.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = SafetyGate()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()