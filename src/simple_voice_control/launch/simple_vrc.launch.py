"""
simple_vrc.launch.py
─────────────────────
Starts all three nodes of the simple_voice_control pipeline:
  1. voice_pipeline_node  — watches folder, enhances, runs Vosk, publishes
  2. confidence_checker   — safety gate 1 (confidence + rapid-change check)
  3. command_validator    — safety gate 2 (maps commands to /cmd_vel)

Supported voice commands:
  Motion:    forward / backward / left / right / stop
             go forward / go backward / turn left / turn right
  Location:  go to kitchen  |  go to room  |  go to bedroom
             go to corridor |  go to hallway | go to office
             (short forms: "kitchen", "room", "office" etc. also work)

Usage:
  ros2 launch simple_voice_control simple_vrc.launch.py

Override any param at the command line, e.g.:
  ros2 launch simple_voice_control simple_vrc.launch.py \\
      confidence_threshold_high:=0.80 \\
      location_duration_kitchen:=8.0 \\
      enable_enhancement:=false

Topics to monitor after launch:
  ros2 topic echo /voice/raw_result
  ros2 topic echo /safety/decision
  ros2 topic echo /cmd_vel
  ros2 topic echo /voice/robot_feedback
  ros2 topic echo /voice/navigation_status
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():

    pkg_share = get_package_share_directory("simple_voice_control")
    params_file = os.path.join(pkg_share, "config", "params.yaml")

    # ── Optional command-line overrides ──────────────────────────────────
    args = [
        DeclareLaunchArgument(
            "watch_dir",
            default_value="/root/simple_vrc_ws/data/input",
            description="Folder to watch for incoming WAV files.",
        ),
        DeclareLaunchArgument(
            "model_path",
            default_value="/root/vosk-models/vosk-model-small-en-us-0.15",
            description="Absolute path to the Vosk model directory.",
        ),
        DeclareLaunchArgument(
            "enable_enhancement",
            default_value="true",
            description="Apply spectral subtraction + Wiener filter before ASR.",
        ),
        DeclareLaunchArgument(
            "confidence_threshold_high",
            default_value="0.70",
            description="Confidence threshold above which commands are accepted.",
        ),
        DeclareLaunchArgument(
            "confidence_threshold_low",
            default_value="0.45",
            description="Confidence threshold below which commands are rejected.",
        ),
        DeclareLaunchArgument(
            "command_duration_sec",
            default_value="0.50",
            description="Seconds the robot moves per motion command.",
        ),
        DeclareLaunchArgument(
            "location_speed_ms",
            default_value="0.20",
            description="Forward speed (m/s) used for all room navigation drives.",
        ),
        DeclareLaunchArgument(
            "location_duration_kitchen",
            default_value="5.0",
            description="Seconds to drive forward for 'go to kitchen'.",
        ),
        DeclareLaunchArgument(
            "location_duration_room",
            default_value="4.0",
            description="Seconds to drive forward for 'go to room' / 'go to bedroom'.",
        ),
        DeclareLaunchArgument(
            "location_duration_corridor",
            default_value="3.0",
            description="Seconds to drive forward for 'go to corridor' / 'go to hallway'.",
        ),
        DeclareLaunchArgument(
            "location_duration_office",
            default_value="6.0",
            description="Seconds to drive forward for 'go to office'.",
        ),
        DeclareLaunchArgument(
            "log_dir",
            default_value="/root/simple_vrc_ws/logs",
            description="Directory for safety event logs.",
        ),
    ]

    # ── Substitutions ─────────────────────────────────────────────────────
    watch_dir    = LaunchConfiguration("watch_dir")
    model_path   = LaunchConfiguration("model_path")
    enable_enh   = LaunchConfiguration("enable_enhancement")
    conf_high    = LaunchConfiguration("confidence_threshold_high")
    conf_low     = LaunchConfiguration("confidence_threshold_low")
    cmd_duration = LaunchConfiguration("command_duration_sec")
    loc_speed    = LaunchConfiguration("location_speed_ms")
    loc_kitchen  = LaunchConfiguration("location_duration_kitchen")
    loc_room     = LaunchConfiguration("location_duration_room")
    loc_corridor = LaunchConfiguration("location_duration_corridor")
    loc_office   = LaunchConfiguration("location_duration_office")
    log_dir      = LaunchConfiguration("log_dir")

    # ─────────────────────────────────────────────────────────────────────
    # Node 1 — Voice Pipeline
    # ─────────────────────────────────────────────────────────────────────
    voice_pipeline = Node(
        package="simple_voice_control",
        executable="voice_pipeline_node",
        name="voice_pipeline_node",
        output="screen",
        parameters=[
            params_file,
            {
                "watch_dir":          watch_dir,
                "model_path":         model_path,
                "enable_enhancement": enable_enh,
            },
        ],
    )

    # ─────────────────────────────────────────────────────────────────────
    # Node 2 — Confidence Checker
    # ─────────────────────────────────────────────────────────────────────
    confidence_checker = Node(
        package="simple_voice_control",
        executable="confidence_checker",
        name="confidence_checker",
        output="screen",
        parameters=[
            params_file,
            {
                "confidence_threshold_high": conf_high,
                "confidence_threshold_low":  conf_low,
                "log_dir":                   log_dir,
            },
        ],
    )

    # ─────────────────────────────────────────────────────────────────────
    # Node 3 — Command Validator
    # Delayed 1 s so confidence_checker is subscribed before first result
    # ─────────────────────────────────────────────────────────────────────
    command_validator = TimerAction(
        period=1.0,
        actions=[
            Node(
                package="simple_voice_control",
                executable="command_validator",
                name="command_validator",
                output="screen",
                parameters=[
                    params_file,
                    {
                        "command_duration_sec":       cmd_duration,
                        "location_speed_ms":          loc_speed,
                        "location_duration_kitchen":  loc_kitchen,
                        "location_duration_room":     loc_room,
                        "location_duration_corridor": loc_corridor,
                        "location_duration_office":   loc_office,
                    },
                ],
            )
        ],
    )

    # ─────────────────────────────────────────────────────────────────────
    # Startup banner
    # ─────────────────────────────────────────────────────────────────────
    banner = LogInfo(
        msg=[
            "\n",
            "══════════════════════════════════════════════════\n",
            "  Simple VRC — Voice-Controlled TurtleBot3\n",
            "══════════════════════════════════════════════════\n",
            "  Watch dir:   ", watch_dir,  "\n",
            "  Enhancement: ", enable_enh, "\n",
            "  Conf high:   ", conf_high,  "  Conf low: ", conf_low, "\n",
            "  Motion dur:  ", cmd_duration, "s\n",
            "──────────────────────────────────────────────────\n",
            "  Location durations (forward drive in seconds):\n",
            "    kitchen=",  loc_kitchen,  "s  room=", loc_room,     "s\n",
            "    corridor=", loc_corridor, "s  office=", loc_office, "s\n",
            "══════════════════════════════════════════════════\n",
            "  Motion commands:   forward / backward / left / right / stop\n",
            "  Location commands: go to kitchen / room / corridor / office\n",
            "══════════════════════════════════════════════════",
        ]
    )

    return LaunchDescription(
        args + [
            banner,
            voice_pipeline,
            confidence_checker,
            command_validator,
        ]
    )
