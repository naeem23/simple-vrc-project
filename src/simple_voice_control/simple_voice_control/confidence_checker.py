#!/usr/bin/env python3
"""
simple_voice_control/confidence_checker.py
───────────────────────────────────────────
ROS 2 Node — Safety layer gate 1/2.

Subscribes to:
  /voice/raw_result          (std_msgs/String)  JSON from voice_pipeline_node

Publishes to:
  /safety/approved_commands  (std_msgs/String)  ACCEPT  → command_validator
  /safety/repeat_request     (std_msgs/String)  REPEAT  → command_validator
  /safety/rejected_commands  (std_msgs/String)  REJECT  → command_validator
  /safety/decision           (std_msgs/String)  full decision record (JSON)

Decision logic (per command):
  conf >= high_thresh                 → ACCEPT
  conf in [low_thresh, high_thresh)   → REQUEST_REPEAT  (if enabled)
  conf <  low_thresh                  → REJECT
  text not in VALID_COMMANDS          → REJECT  (UNKNOWN_COMMAND)
  opposite command < rapid_window_sec → REJECT  (RAPID_DIRECTION_CHANGE)

Parameters (params.yaml, under confidence_checker:):
  confidence_threshold_high   float  default 0.70
  confidence_threshold_low    float  default 0.45
  enable_repeat_request       bool   default true
  log_dir                     str    default /root/simple_vrc_ws/logs
  rapid_change_window_sec     float  default 1.5
"""

import json
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from simple_voice_control.utils import (
    VALID_COMMANDS,
    OPPOSITE_PAIRS,
    LOCATION_COMMAND_ALIASES,
    MOTION_COMMAND_ALIASES,
    SafetyDecision,
    RejectionReason,
    SafetyEvent,
    SafetyEventLogger,
    compute_dynamic_threshold,
)


class ConfidenceChecker(Node):

    def __init__(self):
        super().__init__("confidence_checker")

        # ── parameters ────────────────────────────────────────────────────
        self.declare_parameter("confidence_threshold_high", 0.70)
        self.declare_parameter("confidence_threshold_low",  0.45)
        self.declare_parameter("enable_repeat_request",     True)
        self.declare_parameter("log_dir",                   "/root/simple_vrc_ws/logs")
        self.declare_parameter("rapid_change_window_sec",   1.5)

        self.base_high    = self.get_parameter("confidence_threshold_high").value
        self.base_low     = self.get_parameter("confidence_threshold_low").value
        self.enable_repeat = self.get_parameter("enable_repeat_request").value
        self.log_dir      = self.get_parameter("log_dir").value
        self.rapid_window = self.get_parameter("rapid_change_window_sec").value

        # ── publishers ────────────────────────────────────────────────────
        self.pub_approved = self.create_publisher(String, "/safety/approved_commands", 10)
        self.pub_repeat   = self.create_publisher(String, "/safety/repeat_request",    10)
        self.pub_rejected = self.create_publisher(String, "/safety/rejected_commands", 10)
        self.pub_decision = self.create_publisher(String, "/safety/decision",          10)

        # ── subscriber ────────────────────────────────────────────────────
        self.sub = self.create_subscription(
            String, "/voice/raw_result", self._on_voice_result, 10
        )

        # ── state ─────────────────────────────────────────────────────────
        self._last_command:      str   = ""
        self._last_command_time: float = 0.0

        # ── logger ────────────────────────────────────────────────────────
        self.logger = SafetyEventLogger(self.log_dir, session_name="confidence_checker")

        self.get_logger().info(
            f"ConfidenceChecker started | "
            f"high={self.base_high} low={self.base_low} "
            f"repeat={'ON' if self.enable_repeat else 'OFF'}"
        )

    # ─────────────────────────────────────────────────────────────────────
    # Main callback
    # ─────────────────────────────────────────────────────────────────────

    def _on_voice_result(self, msg: String):
        t_start = time.perf_counter()

        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            data = {"text": msg.data.strip(), "confidence": 0.0}

        text       = data.get("text", "").strip().lower()
        confidence = float(data.get("confidence", 0.0))
        filename   = data.get("filename", None)

        # ── resolve Vosk transcription variants to canonical commands ─────
        # e.g. "the kitchen" → "go to kitchen",  "the left" → "turn left"
        # This must happen before VALID_COMMANDS check and final_action.
        raw_text = text
        text = LOCATION_COMMAND_ALIASES.get(text,
               MOTION_COMMAND_ALIASES.get(text, text))

        # ── compute thresholds (no SNR info in simplified version) ────────
        high_thresh, low_thresh = compute_dynamic_threshold(
            self.base_high, self.base_low, estimated_snr_db=None
        )

        # ── decision logic ────────────────────────────────────────────────
        if text not in VALID_COMMANDS and text != "":
            decision         = SafetyDecision.REJECT
            rejection_reason = RejectionReason.UNKNOWN_COMMAND
        elif confidence >= high_thresh:
            decision         = SafetyDecision.ACCEPT
            rejection_reason = RejectionReason.NONE
        elif confidence >= low_thresh and self.enable_repeat:
            decision         = SafetyDecision.REQUEST_REPEAT
            rejection_reason = RejectionReason.CONFIDENCE_UNCERTAIN
        else:
            decision         = SafetyDecision.REJECT
            rejection_reason = RejectionReason.CONFIDENCE_TOO_LOW

        # ── rapid direction change check ──────────────────────────────────
        now          = time.time()
        rapid_change = False
        if decision == SafetyDecision.ACCEPT and text:
            if self._is_opposite(text, self._last_command):
                elapsed = now - self._last_command_time
                if elapsed < self.rapid_window:
                    decision         = SafetyDecision.REJECT
                    rejection_reason = RejectionReason.RAPID_DIRECTION_CHANGE
                    rapid_change     = True

        # ── build log event ───────────────────────────────────────────────
        latency_ms = (time.perf_counter() - t_start) * 1000
        event = SafetyEvent(
            recognized_text        = f"{raw_text} → {text}" if raw_text != text else text,
            confidence             = confidence,
            audio_file             = filename,
            base_threshold_high    = self.base_high,
            base_threshold_low     = self.base_low,
            applied_threshold_high = high_thresh,
            applied_threshold_low  = low_thresh,
            rapid_direction_change = rapid_change,
            previous_command       = self._last_command,
            decision               = decision.value,
            rejection_reason       = rejection_reason.value,
            final_action           = text if decision == SafetyDecision.ACCEPT else "NONE",
            processing_latency_ms  = latency_ms,
        )
        self.logger.log(event)

        # ── publish decision record ───────────────────────────────────────
        self.pub_decision.publish(String(data=json.dumps(event.to_dict())))

        # ── route to the right downstream topic ──────────────────────────
        if decision == SafetyDecision.ACCEPT:
            payload = json.dumps({
                "command":        text,
                "confidence":     confidence,
                "threshold_used": high_thresh,
            })
            self.pub_approved.publish(String(data=payload))
            self._last_command      = text
            self._last_command_time = now
            self.get_logger().info(
                f"✓ ACCEPT   '{text}' | conf={confidence:.3f} >= {high_thresh:.3f}"
            )

        elif decision == SafetyDecision.REQUEST_REPEAT:
            payload = json.dumps({
                "command":    text,
                "confidence": confidence,
                "message":    "Please repeat your command clearly.",
            })
            self.pub_repeat.publish(String(data=payload))
            self.get_logger().warn(
                f"⟳ REPEAT   '{text}' | conf={confidence:.3f} "
                f"in [{low_thresh:.3f}, {high_thresh:.3f})"
            )

        else:
            payload = json.dumps({
                "command":    text,
                "confidence": confidence,
                "reason":     rejection_reason.value,
            })
            self.pub_rejected.publish(String(data=payload))
            self.get_logger().warn(
                f"✗ REJECT   '{text}' | conf={confidence:.3f} | "
                f"reason={rejection_reason.value}"
            )

    # ─────────────────────────────────────────────────────────────────────
    # Helper
    # ─────────────────────────────────────────────────────────────────────

    def _is_opposite(self, cmd_a: str, cmd_b: str) -> bool:
        if not cmd_a or not cmd_b:
            return False
        for set_a, set_b in OPPOSITE_PAIRS:
            if (cmd_a in set_a and cmd_b in set_b) or \
               (cmd_a in set_b and cmd_b in set_a):
                return True
        return False

    def destroy_node(self):
        self.logger.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ConfidenceChecker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()