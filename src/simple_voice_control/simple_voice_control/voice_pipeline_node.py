#!/usr/bin/env python3
"""
simple_voice_control/voice_pipeline_node.py
────────────────────────────────────────────
Watches a folder for WAV files, processes each one through the
enhancement + ASR pipeline, and publishes the result so the
safety layer can consume it.

Workflow:
  drop WAV into watch_dir
      → (optional) enhance_audio()  [spectral subtraction + Wiener]
      → Vosk ASR
      → publish /voice/raw_result   (JSON)
      → publish /voice/recognized_text  (plain string, for debugging)
      → move processed file to watch_dir/processed/

Subscribes to:  nothing
Publishes to:
  /voice/raw_result       (std_msgs/String)  JSON payload consumed by confidence_checker
  /voice/recognized_text  (std_msgs/String)  plain recognised text (debug)
  /voice/pipeline_status  (std_msgs/String)  progress / error messages

Parameters (all in params.yaml under voice_pipeline:):
  watch_dir          — folder to poll for new WAV files
  model_path         — Vosk model directory
  enable_enhancement — bool, apply spectral_sub + Wiener before ASR
  poll_interval_sec  — how often to scan watch_dir (default 0.5)
"""

import json
import os
import threading
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

# ── Vosk ──────────────────────────────────────────────────────────────────────
try:
    from vosk import Model, KaldiRecognizer
    HAS_VOSK = True
except ImportError:
    HAS_VOSK = False

# ── audio enhancer (same package) ─────────────────────────────────────────────
try:
    from simple_voice_control.audio_enhancer import enhance_audio, load_wav, save_wav
    HAS_ENHANCER = True
except ImportError:
    HAS_ENHANCER = False


class VoicePipelineNode(Node):

    def __init__(self):
        super().__init__("voice_pipeline_node")

        # ── parameters ────────────────────────────────────────────────────
        self.declare_parameter("watch_dir",          "/root/simple_vrc_ws/data/input")
        self.declare_parameter("model_path",         "/root/vosk-models/vosk-model-small-en-us-0.15")
        self.declare_parameter("enable_enhancement", True)
        self.declare_parameter("poll_interval_sec",  0.5)

        # Enhancement stage toggles (new — not in parent project)
        self.declare_parameter("use_bandpass",     True)
        self.declare_parameter("use_spectral_sub", True)
        self.declare_parameter("use_wiener",       True)
        self.declare_parameter("use_rms_norm",     True)

        # Enhancement tuning knobs
        self.declare_parameter("bp_low_hz",        80.0)
        self.declare_parameter("bp_high_hz",       4000.0)
        self.declare_parameter("ss_alpha",         2.0)
        self.declare_parameter("ss_beta",          0.01)
        self.declare_parameter("wiener_smoothing", 0.98)
        self.declare_parameter("target_rms",       0.08)
        self.declare_parameter("noise_frames",     15)

        self.watch_dir     = self.get_parameter("watch_dir").value
        self.model_path    = self.get_parameter("model_path").value
        self.enable_enh    = self.get_parameter("enable_enhancement").value
        self.poll_interval = self.get_parameter("poll_interval_sec").value

        # Collect enhancement kwargs forwarded to enhance_audio()
        self._enh_kwargs = {
            "use_bandpass":     self.get_parameter("use_bandpass").value,
            "use_spectral_sub": self.get_parameter("use_spectral_sub").value,
            "use_wiener":       self.get_parameter("use_wiener").value,
            "use_rms_norm":     self.get_parameter("use_rms_norm").value,
            "bp_low_hz":        self.get_parameter("bp_low_hz").value,
            "bp_high_hz":       self.get_parameter("bp_high_hz").value,
            "ss_alpha":         self.get_parameter("ss_alpha").value,
            "ss_beta":          self.get_parameter("ss_beta").value,
            "wiener_smoothing": self.get_parameter("wiener_smoothing").value,
            "target_rms":       self.get_parameter("target_rms").value,
            "noise_frames":     self.get_parameter("noise_frames").value,
        }

        # ── publishers ────────────────────────────────────────────────────
        self.pub_raw    = self.create_publisher(String, "/voice/raw_result",      10)
        self.pub_text   = self.create_publisher(String, "/voice/recognized_text", 10)
        self.pub_status = self.create_publisher(String, "/voice/pipeline_status", 10)

        # ── prepare directories ───────────────────────────────────────────
        os.makedirs(self.watch_dir, exist_ok=True)
        self._processed_dir = os.path.join(self.watch_dir, "processed")
        os.makedirs(self._processed_dir, exist_ok=True)

        # ── load Vosk model ────────────────────────────────────────────────
        self.vosk_model: Optional[Model] = None
        if HAS_VOSK:
            self._load_vosk_model()
        else:
            self.get_logger().error(
                "Vosk is not installed. Install with: pip install vosk --break-system-packages"
            )

        # ── track already-seen files so we don't re-process ───────────────
        self._seen_files: set[str] = set()

        # ── start folder-watcher in a background thread ───────────────────
        self._watch_thread = threading.Thread(target=self._watch_loop, daemon=True)
        self._watch_thread.start()

        active_stages = " → ".join(s for s, k in [
            ("bandpass",    "use_bandpass"),
            ("spectral_sub","use_spectral_sub"),
            ("wiener",      "use_wiener"),
            ("rms_norm",    "use_rms_norm"),
        ] if self._enh_kwargs.get(k, True)) if self.enable_enh else "disabled"

        self.get_logger().info("=" * 55)
        self.get_logger().info("  Simple VRC — Voice Pipeline Node")
        self.get_logger().info("=" * 55)
        self.get_logger().info(f"  Watch dir:   {self.watch_dir}")
        self.get_logger().info(f"  Model:       {self.model_path}")
        self.get_logger().info(f"  Enhancement: {active_stages}")
        self.get_logger().info(f"  Poll every:  {self.poll_interval}s")
        self.get_logger().info("  Drop a WAV file into the watch dir to process it.")
        self.get_logger().info("=" * 55)

    # ─────────────────────────────────────────────────────────────────────
    # Vosk model loading
    # ─────────────────────────────────────────────────────────────────────

    def _load_vosk_model(self):
        if not os.path.isdir(self.model_path):
            self.get_logger().error(
                f"Vosk model directory not found: '{self.model_path}'. "
                f"Download vosk-model-small-en-us-0.15 and update params.yaml."
            )
            return
        try:
            self.get_logger().info(f"Loading Vosk model from: {self.model_path}")
            self.vosk_model = Model(self.model_path)
            self.get_logger().info("✓ Vosk model loaded.")
        except Exception as exc:
            self.get_logger().error(f"Failed to load Vosk model: {exc}")

    # ─────────────────────────────────────────────────────────────────────
    # Folder watcher
    # ─────────────────────────────────────────────────────────────────────

    def _watch_loop(self):
        """Poll watch_dir for new .wav files at poll_interval_sec."""
        while rclpy.ok():
            try:
                wav_files = sorted(
                    p for p in Path(self.watch_dir).iterdir()
                    if p.suffix.lower() == ".wav"
                    and p.name not in self._seen_files
                    and p.parent == Path(self.watch_dir)   # top-level only
                )
                for wav_path in wav_files:
                    self._seen_files.add(wav_path.name)
                    self._process_file(wav_path)
            except Exception as exc:
                self.get_logger().error(f"Watcher error: {exc}")
            time.sleep(self.poll_interval)

    # ─────────────────────────────────────────────────────────────────────
    # File processing
    # ─────────────────────────────────────────────────────────────────────

    def _process_file(self, wav_path: Path):
        filename = wav_path.name
        self.get_logger().info(f"▶ Processing: {filename}")
        self._publish_status(f"processing:{filename}")

        # ── load audio ────────────────────────────────────────────────────
        audio, sr = self._load_audio(wav_path)
        if audio is None:
            self.get_logger().error(f"  Failed to load: {filename}")
            return

        # ── optional enhancement ──────────────────────────────────────────
        enhancement_info = {"stages_applied": [], "stage_count": 0}
        t_enh = time.perf_counter()
        if self.enable_enh and HAS_ENHANCER:
            try:
                audio = enhance_audio(audio, sr, **self._enh_kwargs)
                enh_ms = (time.perf_counter() - t_enh) * 1000
                stages = [s for s, k in [
                    ("bandpass",    "use_bandpass"),
                    ("spectral_sub","use_spectral_sub"),
                    ("wiener",      "use_wiener"),
                    ("rms_norm",    "use_rms_norm"),
                ] if self._enh_kwargs.get(k, True)]
                enhancement_info = {"stages_applied": stages, "stage_count": len(stages)}
                self.get_logger().info(
                    f"  Enhancement: {'+'.join(stages)} | {enh_ms:.0f}ms"
                )
            except Exception as exc:
                self.get_logger().warn(f"  Enhancement failed ({exc}), using raw audio.")

        # ── Vosk ASR ──────────────────────────────────────────────────────
        t_asr = time.perf_counter()
        text, confidence = self._run_asr(audio, sr)
        asr_ms = (time.perf_counter() - t_asr) * 1000

        self.get_logger().info(
            f"  ASR: '{text}' | conf={confidence:.3f} | {asr_ms:.0f}ms"
        )

        # ── publish ───────────────────────────────────────────────────────
        self._publish_result(text, confidence, filename, enhancement_info)

        # ── move file to processed/ ───────────────────────────────────────
        try:
            dest = Path(self._processed_dir) / filename
            wav_path.rename(dest)
            self.get_logger().info(f"  Moved to processed/")
        except Exception as exc:
            self.get_logger().warn(f"  Could not move file: {exc}")

    # ─────────────────────────────────────────────────────────────────────
    # Audio loading
    # ─────────────────────────────────────────────────────────────────────

    def _load_audio(self, wav_path: Path) -> Tuple[Optional[np.ndarray], int]:
        """Load WAV file.  Returns (float32_array, sample_rate) or (None, 0)."""
        try:
            if HAS_ENHANCER:
                sr, audio = load_wav(str(wav_path))
                return audio, sr
            # Fallback: stdlib wave module
            import wave as wave_mod
            with wave_mod.open(str(wav_path), "rb") as wf:
                sr  = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
                audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                return audio, sr
        except Exception as exc:
            self.get_logger().error(f"  Load error: {exc}")
            return None, 0

    # ─────────────────────────────────────────────────────────────────────
    # Vosk ASR
    # ─────────────────────────────────────────────────────────────────────

    def _run_asr(self, audio: np.ndarray, sr: int) -> Tuple[str, float]:
        """
        Run Vosk on float32 audio.
        Confidence: mean of per-word 'conf' values from Vosk's word-level result.
        Falls back to 0.75 for known commands / 0.40 for unknown if words absent.
        Returns (text, confidence).
        """
        if self.vosk_model is None:
            return "", 0.0

        try:
            audio_int16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
            recognizer  = KaldiRecognizer(self.vosk_model, sr)
            recognizer.SetWords(True)   # enables per-word confidence

            chunk_size = 4000
            for i in range(0, len(audio_int16), chunk_size):
                recognizer.AcceptWaveform(audio_int16[i:i + chunk_size].tobytes())

            result = json.loads(recognizer.FinalResult())
            text   = result.get("text", "").strip().lower()

            # Extract word-level confidence (Vosk 'result' key)
            confidence = 0.0
            words = result.get("result", [])
            if words:
                confs      = [w.get("conf", 0.0) for w in words]
                confidence = float(np.mean(confs))
            elif text:
                # No per-word data available: heuristic fallback
                from simple_voice_control.utils import VALID_COMMANDS
                confidence = 0.75 if text in VALID_COMMANDS else 0.40

            return text, confidence

        except Exception as exc:
            self.get_logger().error(f"  ASR error: {exc}")
            return "", 0.0

    # ─────────────────────────────────────────────────────────────────────
    # Publishers
    # ─────────────────────────────────────────────────────────────────────

    def _publish_result(self, text: str, confidence: float, filename: str,
                         enhancement_info: dict = None):
        """
        Publish to /voice/raw_result (JSON consumed by confidence_checker)
        and /voice/recognized_text (plain string for debugging).
        """
        payload = {
            "text":             text,
            "confidence":       round(confidence, 4),
            "filename":         filename,
            "enhancement_info": enhancement_info or {},
        }
        self.pub_raw.publish(String(data=json.dumps(payload)))
        if text:
            self.pub_text.publish(String(data=text))

    def _publish_status(self, message: str):
        self.pub_status.publish(String(data=message))


def main(args=None):
    rclpy.init(args=args)
    node = VoicePipelineNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
