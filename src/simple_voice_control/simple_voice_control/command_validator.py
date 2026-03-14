#!/usr/bin/env python3
"""
simple_voice_control/command_validator.py
──────────────────────────────────────────
ROS 2 Node — Safety layer gate 2/2.
Final step between the safety layer and the robot.

Handles two command categories:

  MOTION commands  (forward / backward / left / right / stop)
    → single /cmd_vel for command_duration_sec, then stop

  LOCATION commands  (go to kitchen / go to room / go to corridor / go to office)
    → drives forward at location_speed_ms for the location's configured
      duration (e.g. kitchen = 5 s), then stops
    → simulates "navigating to a room" without a real map or Nav2

Subscribes to:
  /safety/approved_commands  (std_msgs/String)  ACCEPT from confidence_checker
  /safety/repeat_request     (std_msgs/String)  REPEAT from confidence_checker
  /safety/rejected_commands  (std_msgs/String)  REJECT from confidence_checker

Publishes to:
  /cmd_vel                 (geometry_msgs/Twist)  robot velocity commands
  /voice/robot_feedback    (std_msgs/String)      human-readable feedback
  /voice/navigation_status (std_msgs/String)      navigation progress events

Parameters (params.yaml, under command_validator:):
  command_duration_sec       float  default 0.50   -- motion command duration
  location_speed_ms          float  default 0.20   -- forward speed for room nav (m/s)
  location_duration_kitchen  float  default 5.0    -- seconds to drive to kitchen
  location_duration_room     float  default 4.0    -- seconds to drive to room/bedroom
  location_duration_corridor float  default 3.0    -- seconds to drive to corridor/hallway
  location_duration_office   float  default 6.0    -- seconds to drive to office
"""

import json
import threading
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

try:
    from geometry_msgs.msg import Twist
    HAS_GEOMETRY = True
except ImportError:
    HAS_GEOMETRY = False

from simple_voice_control.utils import (
    MOTION_COMMANDS,
    LOCATION_COMMANDS,
    LOCATION_COMMAND_ALIASES,
    MOTION_COMMAND_ALIASES,
)

# ── Velocity table for motion commands ────────────────────────────────────────
# (linear_x m/s, angular_z rad/s)
MOTION_VELOCITIES = {
    "forward":     ( 0.20,  0.00),
    "go forward":  ( 0.20,  0.00),
    "backward":    (-0.20,  0.00),
    "go backward": (-0.20,  0.00),
    "left":        ( 0.00,  0.50),
    "turn left":   ( 0.00,  0.50),
    "right":       ( 0.00, -0.50),
    "turn right":  ( 0.00, -0.50),
    "stop":        ( 0.00,  0.00),
}

FEEDBACK = {
    "accept":     "Command executed: {command}",
    "navigating": "Navigating to {destination} ({duration:.1f}s)...",
    "arrived":    "Arrived at {destination}.",
    "repeat":     "Please repeat your command more clearly.",
    "reject":     "Command rejected ({reason}). Please try again.",
    "unknown":    "Unrecognised command. Say: forward / backward / left / right / stop"
                  " / go to kitchen / go to room / go to corridor / go to office.",
}


class CommandValidator(Node):

    def __init__(self):
        super().__init__("command_validator")

        # ── parameters ────────────────────────────────────────────────────
        self.declare_parameter("command_duration_sec",       0.50)
        self.declare_parameter("location_speed_ms",          0.20)
        self.declare_parameter("location_duration_kitchen",  5.0)
        self.declare_parameter("location_duration_room",     4.0)
        self.declare_parameter("location_duration_corridor", 3.0)
        self.declare_parameter("location_duration_office",   6.0)

        self.motion_duration = self.get_parameter("command_duration_sec").value
        self.location_speed  = self.get_parameter("location_speed_ms").value

        # Map canonical location command to drive duration in seconds
        self._location_durations: dict[str, float] = {
            "go to kitchen":  self.get_parameter("location_duration_kitchen").value,
            "go to room":     self.get_parameter("location_duration_room").value,
            "go to bedroom":  self.get_parameter("location_duration_room").value,
            "go to corridor": self.get_parameter("location_duration_corridor").value,
            "go to hallway":  self.get_parameter("location_duration_corridor").value,
            "go to office":   self.get_parameter("location_duration_office").value,
        }

        # ── publishers ────────────────────────────────────────────────────
        self.pub_feedback   = self.create_publisher(String, "/voice/robot_feedback",    10)
        self.pub_nav_status = self.create_publisher(String, "/voice/navigation_status", 10)
        if HAS_GEOMETRY:
            self.pub_cmdvel = self.create_publisher(Twist, "/cmd_vel", 10)
        else:
            self.pub_cmdvel = None

        # ── subscribers ───────────────────────────────────────────────────
        self.create_subscription(
            String, "/safety/approved_commands", self._on_approved, 10
        )
        self.create_subscription(
            String, "/safety/repeat_request", self._on_repeat, 10
        )
        self.create_subscription(
            String, "/safety/rejected_commands", self._on_rejected, 10
        )

        # ── guard: prevent two navigation tasks running simultaneously ────
        self._nav_lock   = threading.Lock()
        self._nav_active = False

        # ── metrics ───────────────────────────────────────────────────────
        self._total:    int = 0
        self._executed: int = 0
        self._repeats:  int = 0
        self._rejected: int = 0
        self._session_start = time.time()

        self.create_timer(30.0, self._log_metrics)

        self.get_logger().info(
            f"CommandValidator started | "
            f"geometry={'yes' if HAS_GEOMETRY else 'log-only'} | "
            f"motion_dur={self.motion_duration}s | "
            f"location_speed={self.location_speed}m/s"
        )
        self.get_logger().info(
            "  Location durations: " +
            " | ".join(
                f"{k.replace('go to ', '')}={v}s"
                for k, v in self._location_durations.items()
                if "hallway" not in k and "bedroom" not in k
            )
        )

    # ─────────────────────────────────────────────────────────────────────
    # Approved command: dispatch to motion or navigation handler
    # ─────────────────────────────────────────────────────────────────────

    def _on_approved(self, msg: String):
        self._total += 1

        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            data = {"command": msg.data.strip()}

        raw_command = data.get("command", "").strip().lower()

        # Resolve alias → canonical command.
        # Check location aliases first, then motion aliases.
        command = LOCATION_COMMAND_ALIASES.get(raw_command,
                  MOTION_COMMAND_ALIASES.get(raw_command, raw_command))

        if command in MOTION_COMMANDS:
            self._execute_motion(command)
        elif command in LOCATION_COMMANDS:
            self._execute_navigation(command)
        else:
            self.get_logger().warn(f"Unhandled command after approval: '{command}'")
            self._publish_feedback("unknown")

    # ─────────────────────────────────────────────────────────────────────
    # Motion command: single velocity burst
    # ─────────────────────────────────────────────────────────────────────

    def _execute_motion(self, command: str):
        lin, ang = MOTION_VELOCITIES[command]
        self._send_velocity(lin, ang)

        if lin != 0.0 or ang != 0.0:
            dur = self.motion_duration
            def _stop():
                time.sleep(dur)
                self._send_velocity(0.0, 0.0)
            threading.Thread(target=_stop, daemon=True).start()

        self._executed += 1
        self._publish_feedback("accept", command=command)
        self.get_logger().info(
            f"MOTION   '{command}' | lin={lin:.2f} ang={ang:.2f} "
            f"dur={self.motion_duration}s"
        )

    # ─────────────────────────────────────────────────────────────────────
    # Location command: timed forward drive in a background thread
    # ─────────────────────────────────────────────────────────────────────

    def _execute_navigation(self, command: str):
        """
        Drive straight forward at location_speed for the configured duration,
        then stop. Runs in a background thread so the ROS spin loop stays live.
        A lock blocks a second navigation command while one is already running.
        """
        with self._nav_lock:
            if self._nav_active:
                self.get_logger().warn(
                    f"Navigation already in progress — ignoring '{command}'."
                )
                self._publish_feedback("reject", reason="NAVIGATION_BUSY")
                return
            self._nav_active = True

        duration    = self._location_durations.get(command, 4.0)
        destination = command.replace("go to ", "").title()   # e.g. "Kitchen"

        self._executed += 1
        self._publish_feedback("navigating", destination=destination, duration=duration)
        self._publish_nav_status("START", command, destination, duration)
        self.get_logger().info(
            f"NAVIGATE '{command}' | speed={self.location_speed}m/s "
            f"dur={duration}s  -->  {destination}"
        )

        def _nav_thread():
            try:
                self._send_velocity(self.location_speed, 0.0)
                time.sleep(duration)
                self._send_velocity(0.0, 0.0)

                self._publish_feedback("arrived", destination=destination)
                self._publish_nav_status("ARRIVED", command, destination, duration)
                self.get_logger().info(f"ARRIVED  at {destination}")
            finally:
                with self._nav_lock:
                    self._nav_active = False

        threading.Thread(target=_nav_thread, daemon=True).start()

    # ─────────────────────────────────────────────────────────────────────
    # Repeat / reject pass-through
    # ─────────────────────────────────────────────────────────────────────

    def _on_repeat(self, msg: String):
        self._total += 1
        self._repeats += 1
        self._publish_feedback("repeat")
        self.get_logger().warn("Repeat request sent to user.")

    def _on_rejected(self, msg: String):
        self._total += 1
        self._rejected += 1
        try:
            reason = json.loads(msg.data).get("reason", "UNKNOWN")
        except Exception:
            reason = "UNKNOWN"
        self._publish_feedback("reject", reason=reason)

    # ─────────────────────────────────────────────────────────────────────
    # Velocity helpers
    # ─────────────────────────────────────────────────────────────────────

    def _send_velocity(self, linear: float, angular: float):
        if HAS_GEOMETRY and self.pub_cmdvel:
            twist = Twist()
            twist.linear.x  = linear
            twist.angular.z = angular
            self.pub_cmdvel.publish(twist)
        else:
            self.get_logger().info(
                f"[sim] /cmd_vel linear={linear:.2f} angular={angular:.2f}"
            )

    # ─────────────────────────────────────────────────────────────────────
    # Feedback and nav-status publishers
    # ─────────────────────────────────────────────────────────────────────

    def _publish_feedback(self, key: str, **kwargs):
        template = FEEDBACK.get(key, "")
        try:
            message = template.format(**kwargs)
        except KeyError:
            message = template
        payload = json.dumps({"type": key, "message": message})
        self.pub_feedback.publish(String(data=payload))

    def _publish_nav_status(self, event: str, command: str,
                             destination: str, duration: float):
        payload = json.dumps({
            "event":        event,          # "START" or "ARRIVED"
            "command":      command,
            "destination":  destination,
            "duration_sec": duration,
            "timestamp":    time.time(),
        })
        self.pub_nav_status.publish(String(data=payload))

    # ─────────────────────────────────────────────────────────────────────
    # Periodic metrics
    # ─────────────────────────────────────────────────────────────────────

    def _log_metrics(self):
        if self._total == 0:
            return
        uptime       = time.time() - self._session_start
        success_rate = self._executed / self._total * 100
        self.get_logger().info(
            f"\n-- Metrics ------------------\n"
            f"  Uptime:    {uptime:.0f}s\n"
            f"  Total:     {self._total}\n"
            f"  Executed:  {self._executed} ({success_rate:.1f}%)\n"
            f"  Repeats:   {self._repeats}\n"
            f"  Rejected:  {self._rejected}\n"
            f"-----------------------------"
        )

    def destroy_node(self):
        self._send_velocity(0.0, 0.0)   # safety: stop robot on shutdown
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CommandValidator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
