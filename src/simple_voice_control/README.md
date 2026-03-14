# simple_voice_control

## Quick start (Docker on Windows)

```bash
# 1. Unpack the archive
tar -xzf simple_vrc_ws.tar.gz
cd simple_vrc_ws

# 2. Build the image (first time — downloads ~1 GB, includes Vosk model)
docker compose build

# 3. Start Gazebo + TurtleBot3 in one terminal
docker compose up gazebo_sim

# 4. Start the voice pipeline in a second terminal
docker compose up vrc_pipeline

# 5. Drop a WAV file into the watched folder (from Windows Explorer or cmd)
copy my_command.wav data\input\

# 6. Watch what happens
docker exec -it simple_vrc bash
ros2 topic echo /voice/robot_feedback
ros2 topic echo /cmd_vel
```

> **Windows display / Gazebo GUI note:**
> Gazebo needs an X server to show its window. Install VcXsrv, start it with
> "Disable access control" checked, then create a `.env` file next to
> `docker-compose.yml` containing: `DISPLAY=host.docker.internal:0.0`
> If you only need the pipeline and not the Gazebo window, uncomment
> `GAZEBO_HEADLESS=1` in `docker-compose.yml`.

---


Simplified clone of the VRC Group 2 voice-controlled TurtleBot3 simulation
(Frankfurt UAS, March 2026).

## What it does

Drop a WAV file into a watched folder → the pipeline enhances it, runs Vosk
ASR, evaluates confidence, and either moves the robot or asks you to repeat.

```
WAV file (watched folder)
    ↓
voice_pipeline_node
    → spectral subtraction + Wiener filter  (if enabled)
    → Vosk ASR  → /voice/raw_result  {text, confidence, filename}
    ↓
confidence_checker
    → ACCEPT  → /safety/approved_commands
    → REPEAT  → /safety/repeat_request
    → REJECT  → /safety/rejected_commands
    ↓
command_validator
    → /cmd_vel                (moves TurtleBot3)
    → /voice/robot_feedback   (human-readable result)
```

## Project structure

```
simple_vrc_ws/
└── src/
    └── simple_voice_control/
        ├── simple_voice_control/
        │   ├── __init__.py
        │   ├── audio_enhancer.py        ← spectral subtraction + Wiener
        │   ├── voice_pipeline_node.py   ← folder watcher + ASR node
        │   ├── confidence_checker.py    ← safety layer node 1
        │   ├── command_validator.py     ← safety layer node 2
        │   └── utils.py                 ← shared enums, data classes
        ├── launch/
        │   └── simple_vrc.launch.py
        ├── config/
        │   └── params.yaml
        ├── resource/
        │   └── simple_voice_control
        ├── package.xml
        ├── setup.py
        └── setup.cfg
```

## Dependencies

- ROS 2 Humble
- Python 3.10+
- `vosk` — offline ASR
- `scipy`, `numpy` — audio processing
- `geometry_msgs` — for `/cmd_vel` Twist messages

Install Python dependencies inside the container:
```bash
pip install vosk scipy numpy --break-system-packages
```

Download the Vosk model:
```bash
cd /root
wget https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
unzip vosk-model-small-en-us-0.15.zip -d vosk-models/
```

## Build

```bash
cd /root/simple_vrc_ws
colcon build --symlink-install
source install/setup.bash
```

## Launch

```bash
ros2 launch simple_voice_control simple_vrc.launch.py
```

Override parameters on the command line:
```bash
ros2 launch simple_voice_control simple_vrc.launch.py \
    confidence_threshold_high:=0.80 \
    enable_enhancement:=false \
    command_duration_sec:=1.0
```

## Using it

Create the input directory and drop a WAV file in:
```bash
mkdir -p /root/simple_vrc_ws/data/input
cp my_command.wav /root/simple_vrc_ws/data/input/
```

The pipeline picks it up within 0.5 s, processes it, and moves the file
to `data/input/processed/` when done.

Monitor what is happening:
```bash
ros2 topic echo /voice/raw_result        # ASR output + confidence
ros2 topic echo /safety/decision         # full decision record
ros2 topic echo /cmd_vel                 # robot velocity commands
ros2 topic echo /voice/robot_feedback    # human-readable outcome
```

## Supported voice commands

| Say              | Robot action              |
|------------------|---------------------------|
| forward          | move forward 0.20 m/s     |
| go forward       | move forward 0.20 m/s     |
| backward         | move backward 0.20 m/s    |
| go backward      | move backward 0.20 m/s    |
| left / turn left | rotate left 0.50 rad/s    |
| right / turn right | rotate right 0.50 rad/s |
| stop             | zero velocity immediately |

## Tuning params.yaml

| Parameter | Default | Effect |
|---|---|---|
| `enable_enhancement` | `true` | Toggle spectral subtraction + Wiener |
| `confidence_threshold_high` | `0.70` | ACCEPT threshold |
| `confidence_threshold_low` | `0.45` | REPEAT / REJECT boundary |
| `enable_repeat_request` | `true` | Ask to repeat vs hard-reject uncertain commands |
| `command_duration_sec` | `0.50` | Seconds robot moves per command |
| `rapid_change_window_sec` | `1.5` | Min gap between opposite commands |

## Logs

Safety event logs (JSON-lines) are written to `/root/simple_vrc_ws/logs/`.
Each session creates two files:
- `confidence_checker.jsonl` — one record per command
- `confidence_checker_summary.json` — aggregate stats

## Differences from VRC Group 2 original

| Feature | Original | This clone |
|---|---|---|
| Input | Batch WAV files + manifest | Single WAV, folder-watched |
| Enhancement algorithms | 5 (bandpass, pre-emphasis, spectral sub, Wiener, adaptive) | 2 (spectral sub + Wiener) |
| Safety nodes | 3 (confidence_checker + safety_monitor + command_validator) | 2 (confidence_checker + command_validator) |
| Packages | 3 (voice_control, noise_simulator, safety_layer) | 1 (simple_voice_control) |
| Noise generation tools | Yes | No — provide your own WAV files |
