"""
simple_voice_control/audio_enhancer.py
───────────────────────────────────────
Four-stage audio enhancement pipeline:

  Stage 1 — Bandpass Filter          (NEW — not in parent project)
  Stage 2 — Spectral Subtraction     (kept from parent)
  Stage 3 — Wiener Filter            (kept from parent)
  Stage 4 — RMS Normalisation        (NEW — not in parent project)

Why these additions differ from the parent (VRC Group 2):
  The parent project runs spectral subtraction → Wiener only.
  We prepend a bandpass filter to remove frequencies outside human
  speech (below 80 Hz and above 4000 Hz) BEFORE noise estimation,
  so the noise estimate is not polluted by out-of-band energy.
  We also append RMS normalisation so that every audio file arrives
  at Vosk at a consistent loudness level regardless of recording
  volume — important for a file-drop pipeline where WAV levels vary.

Public API (drop-in compatible with original):
  load_wav(path)            → (sample_rate, float32_array)
  save_wav(path, sr, data)
  enhance_audio(audio, sr,
                use_bandpass=True,
                use_spectral_sub=True,
                use_wiener=True,
                use_rms_norm=True,
                **kwargs)   → float32_array

  get_enhancement_info()    → dict   (for logging — NEW)
"""

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt


# ─────────────────────────────────────────────────────────────────────────────
# I/O helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_wav(path: str):
    """Return (sample_rate, float32_mono_array)."""
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)            # stereo → mono
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    else:
        data = data.astype(np.float32)
    return sr, data


def save_wav(path: str, sr: int, data: np.ndarray):
    """Clip to [-1, 1] and write as int16 WAV."""
    data = np.clip(data, -1.0, 1.0)
    wavfile.write(path, sr, (data * 32767).astype(np.int16))


# ─────────────────────────────────────────────────────────────────────────────
# STFT helpers (internal — shared by spectral subtraction and Wiener)
# ─────────────────────────────────────────────────────────────────────────────

def _stft(audio: np.ndarray, n_fft: int, hop: int, win: np.ndarray) -> np.ndarray:
    frames = []
    for start in range(0, len(audio) - n_fft + 1, hop):
        frame = audio[start:start + n_fft] * win
        frames.append(np.fft.rfft(frame))
    return np.array(frames)   # shape: (T, F)


def _istft(spec: np.ndarray, hop: int, win: np.ndarray, length: int) -> np.ndarray:
    n_fft = (spec.shape[1] - 1) * 2
    out   = np.zeros(length + n_fft, dtype=np.float32)
    norm  = np.zeros(length + n_fft, dtype=np.float32)
    for i, frame in enumerate(spec):
        td    = np.fft.irfft(frame).real * win
        start = i * hop
        out[start:start + n_fft]  += td
        norm[start:start + n_fft] += win ** 2
    norm = np.where(norm < 1e-8, 1.0, norm)
    return (out / norm)[:length]


def _estimate_noise_spectrum(spec_mag: np.ndarray,
                              noise_frames: int = 10) -> np.ndarray:
    """Use the quietest frames to estimate the noise power spectrum."""
    frame_energy = spec_mag.mean(axis=1)
    sorted_idx   = np.argsort(frame_energy)
    quiet_frames = sorted_idx[:noise_frames]
    return spec_mag[quiet_frames].mean(axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — Bandpass Filter  (NEW)
# ─────────────────────────────────────────────────────────────────────────────

def bandpass_filter(audio: np.ndarray, sr: int,
                    low_hz: float = 80.0,
                    high_hz: float = 4000.0,
                    order: int = 4) -> np.ndarray:
    """
    Butterworth bandpass filter — keeps only 80 Hz to 4000 Hz.

    Why this is here:
      Human speech energy sits between ~80 Hz (fundamental pitch) and
      ~4000 Hz (consonant fricatives). Everything outside that range is
      either low-frequency rumble (HVAC, robot motors) or high-frequency
      hiss (electronics, mic self-noise). Removing both BEFORE spectral
      subtraction means the noise estimator in Stage 2 works on a cleaner
      signal, producing a more accurate noise profile.

    The parent project does not apply any bandpass step — it estimates
    noise from the full-spectrum signal, which can inflate the noise
    estimate when out-of-band energy is present.

    Parameters:
      low_hz   — lower cutoff (default 80 Hz)
      high_hz  — upper cutoff (default 4000 Hz)
      order    — Butterworth filter order (default 4 — good roll-off, stable)
    """
    nyq = sr / 2.0
    low  = low_hz  / nyq
    high = high_hz / nyq

    # Clamp to valid range — prevents instability if sr is low
    low  = max(low,  1e-4)
    high = min(high, 0.999)

    if low >= high:
        # Edge case: very low sample rate where ranges collapse — skip filter
        return audio

    sos = butter(order, [low, high], btype="band", output="sos")
    return sosfilt(sos, audio).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — Spectral Subtraction  (kept from parent)
# ─────────────────────────────────────────────────────────────────────────────

def spectral_subtraction(audio: np.ndarray, sr: int,
                          n_fft: int = 512,
                          hop_ratio: float = 0.5,
                          alpha: float = 2.0,
                          beta: float = 0.01,
                          noise_frames: int = 15) -> np.ndarray:
    """
    Power spectral subtraction with over-subtraction factor alpha.
    beta prevents musical noise (spectral floor).

    Identical to the parent project implementation.
    Runs after the bandpass filter so its noise estimate is cleaner.
    """
    hop = int(n_fft * hop_ratio)
    win = np.hanning(n_fft).astype(np.float32)

    spec       = _stft(audio, n_fft, hop, win)
    spec_mag   = np.abs(spec)
    spec_phase = np.angle(spec)

    noise_mag = _estimate_noise_spectrum(spec_mag, noise_frames)

    spec_pow  = spec_mag ** 2
    noise_pow = noise_mag ** 2
    clean_pow = spec_pow - alpha * noise_pow
    floor     = beta * spec_pow
    clean_pow = np.maximum(clean_pow, floor)
    clean_mag = np.sqrt(clean_pow)

    clean_spec = clean_mag * np.exp(1j * spec_phase)
    return _istft(clean_spec, hop, win, len(audio))


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 — Wiener Filter  (kept from parent)
# ─────────────────────────────────────────────────────────────────────────────

def wiener_filter(audio: np.ndarray, sr: int,
                  n_fft: int = 512,
                  hop_ratio: float = 0.5,
                  noise_frames: int = 15,
                  smoothing: float = 0.98) -> np.ndarray:
    """
    MMSE Wiener filter with temporal smoothing of the noise estimate.
    H(f) = SNR(f) / (1 + SNR(f))

    Identical to the parent project implementation.
    """
    hop = int(n_fft * hop_ratio)
    win = np.hanning(n_fft).astype(np.float32)

    spec      = _stft(audio, n_fft, hop, win)
    spec_pow  = np.abs(spec) ** 2

    noise_pow        = _estimate_noise_spectrum(np.abs(spec), noise_frames) ** 2
    noise_pow_smooth = noise_pow.copy()

    clean_frames = []
    for i, frame_pow in enumerate(spec_pow):
        if frame_pow.mean() < noise_pow_smooth.mean() * 1.5:
            noise_pow_smooth = (smoothing * noise_pow_smooth
                                + (1 - smoothing) * frame_pow)
        snr = np.maximum(frame_pow / (noise_pow_smooth + 1e-10) - 1.0, 0.0)
        H   = snr / (1.0 + snr)
        H   = np.maximum(H, 0.05)    # floor prevents over-suppression
        clean_frames.append(spec[i] * H)

    clean_spec = np.array(clean_frames)
    return _istft(clean_spec, hop, win, len(audio))


# ─────────────────────────────────────────────────────────────────────────────
# Stage 4 — RMS Normalisation  (NEW)
# ─────────────────────────────────────────────────────────────────────────────

def rms_normalise(audio: np.ndarray,
                  target_rms: float = 0.08) -> np.ndarray:
    """
    Root-Mean-Square loudness normalisation.

    Why this is here:
      In a file-drop pipeline, WAV files come from many sources —
      gTTS, voice recordings, varying microphone gains. A quiet file
      (low RMS) will produce low Vosk confidence even after spectral
      subtraction and Wiener filtering, because Vosk's acoustic model
      was trained on consistently-levelled audio.

      This stage scales every file to the same RMS level (default 0.08,
      roughly -22 dBFS) so Vosk receives a consistent input regardless
      of the original recording volume.

    The parent project does not include any loudness normalisation step.
    Our normalisation runs last so it does not interact with the
    noise-estimation steps in Stages 2 and 3.

    Parameters:
      target_rms — target RMS amplitude (default 0.08 ≈ -22 dBFS)
                   Safe range: 0.05 – 0.15. Higher values risk clipping.
    """
    rms = np.sqrt(np.mean(audio ** 2))
    if rms < 1e-8:
        return audio           # silence — do not scale
    scaled = audio * (target_rms / rms)
    return np.clip(scaled, -1.0, 1.0).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Enhancement metadata  (NEW — used by logger in Segment 3)
# ─────────────────────────────────────────────────────────────────────────────

def get_enhancement_info(use_bandpass: bool,
                          use_spectral_sub: bool,
                          use_wiener: bool,
                          use_rms_norm: bool) -> dict:
    """
    Return a dict describing which stages ran — written into each log entry.
    This makes it easy to compare log entries across different configurations.
    """
    stages = []
    if use_bandpass:     stages.append("bandpass_filter")
    if use_spectral_sub: stages.append("spectral_subtraction")
    if use_wiener:       stages.append("wiener_filter")
    if use_rms_norm:     stages.append("rms_normalisation")
    return {
        "stages_applied": stages,
        "stage_count":    len(stages),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Public pipeline entry point
# ─────────────────────────────────────────────────────────────────────────────

def enhance_audio(audio: np.ndarray, sr: int,
                  use_bandpass:     bool = True,
                  use_spectral_sub: bool = True,
                  use_wiener:       bool = True,
                  use_rms_norm:     bool = True,
                  # kept for backward compat with old calls that pass normalize=
                  normalize:        bool = True,
                  **kwargs) -> np.ndarray:
    """
    Run the four-stage enhancement pipeline:
      1. bandpass_filter       → remove out-of-band noise  (NEW)
      2. spectral_subtraction  → subtract estimated noise spectrum
      3. wiener_filter         → MMSE gain suppression
      4. rms_normalise         → equalise loudness          (NEW)

    Keyword arguments forwarded to individual stages:
      bp_low_hz        (float, default  80.0) — bandpass lower cutoff
      bp_high_hz       (float, default 4000.0)— bandpass upper cutoff
      bp_order         (int,   default 4)     — Butterworth order
      ss_alpha         (float, default 2.0)   — spectral subtraction strength
      ss_beta          (float, default 0.01)  — spectral floor factor
      noise_frames     (int,   default 15)    — frames used for noise estimate
      wiener_smoothing (float, default 0.98)  — Wiener noise-estimate smoothing
      target_rms       (float, default 0.08)  — RMS normalisation target

    Returns float32 array, same length as input.
    """
    enhanced = audio.copy()

    # Stage 1 — Bandpass filter
    if use_bandpass:
        enhanced = bandpass_filter(
            enhanced, sr,
            low_hz=kwargs.get("bp_low_hz",   80.0),
            high_hz=kwargs.get("bp_high_hz", 4000.0),
            order=kwargs.get("bp_order",     4),
        )

    # Stage 2 — Spectral subtraction
    if use_spectral_sub:
        enhanced = spectral_subtraction(
            enhanced, sr,
            alpha=kwargs.get("ss_alpha",       2.0),
            beta=kwargs.get("ss_beta",         0.01),
            noise_frames=kwargs.get("noise_frames", 15),
        )

    # Stage 3 — Wiener filter
    if use_wiener:
        enhanced = wiener_filter(
            enhanced, sr,
            noise_frames=kwargs.get("noise_frames",     15),
            smoothing=kwargs.get("wiener_smoothing", 0.98),
        )

    # Stage 4 — RMS normalisation
    # 'normalize' kept for backward compat — either flag enables this stage
    if use_rms_norm or normalize:
        enhanced = rms_normalise(
            enhanced,
            target_rms=kwargs.get("target_rms", 0.08),
        )

    return enhanced.astype(np.float32)
