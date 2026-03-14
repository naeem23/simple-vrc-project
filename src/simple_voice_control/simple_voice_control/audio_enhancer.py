"""
simple_voice_control/audio_enhancer.py
───────────────────────────────────────
Simplified audio enhancement pipeline — two algorithms only:
  1. Spectral Subtraction
  2. Wiener Filter

Removed from original VRC Group 2 audio_enhancer.py:
  - bandpass_filter
  - pre_emphasis / de_emphasis
  - median_smooth_spectrum
  - process_file (batch helper)

Public API (unchanged from original, drop-in compatible):
  load_wav(path)              → (sample_rate, float32_array)
  save_wav(path, sr, data)
  enhance_audio(audio, sr,
                use_spectral_sub=True,
                use_wiener=True,
                normalize=True,
                **kwargs)     → float32_array
"""

import numpy as np
from scipy.io import wavfile


# ─────────────────────────────────────────────────────────────────────────────
# I/O helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_wav(path: str):
    """Return (sample_rate, float32_mono_array)."""
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)           # stereo → mono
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
# STFT helpers (internal)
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


# ─────────────────────────────────────────────────────────────────────────────
# Noise estimation from quietest frames
# ─────────────────────────────────────────────────────────────────────────────

def _estimate_noise_spectrum(spec_mag: np.ndarray,
                              noise_frames: int = 10) -> np.ndarray:
    """Use the quietest frames to estimate noise power spectrum."""
    frame_energy = spec_mag.mean(axis=1)
    sorted_idx   = np.argsort(frame_energy)
    quiet_frames = sorted_idx[:noise_frames]
    return spec_mag[quiet_frames].mean(axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Spectral Subtraction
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
# 2. Wiener Filter
# ─────────────────────────────────────────────────────────────────────────────

def wiener_filter(audio: np.ndarray, sr: int,
                  n_fft: int = 512,
                  hop_ratio: float = 0.5,
                  noise_frames: int = 15,
                  smoothing: float = 0.98) -> np.ndarray:
    """
    MMSE Wiener filter with temporal smoothing of the noise estimate.
    H(f) = SNR(f) / (1 + SNR(f))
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
            noise_pow_smooth = smoothing * noise_pow_smooth + (1 - smoothing) * frame_pow
        snr  = np.maximum(frame_pow / (noise_pow_smooth + 1e-10) - 1.0, 0.0)
        H    = snr / (1.0 + snr)
        H    = np.maximum(H, 0.05)   # floor to prevent over-suppression
        clean_frames.append(spec[i] * H)

    clean_spec = np.array(clean_frames)
    return _istft(clean_spec, hop, win, len(audio))


# ─────────────────────────────────────────────────────────────────────────────
# Normalisation
# ─────────────────────────────────────────────────────────────────────────────

def _rms_normalize(audio: np.ndarray, target_rms: float = 0.1) -> np.ndarray:
    rms = np.sqrt(np.mean(audio ** 2))
    if rms < 1e-8:
        return audio
    return audio * (target_rms / rms)


# ─────────────────────────────────────────────────────────────────────────────
# Public pipeline entry point
# ─────────────────────────────────────────────────────────────────────────────

def enhance_audio(audio: np.ndarray, sr: int,
                  use_spectral_sub: bool = True,
                  use_wiener: bool = True,
                  normalize: bool = True,
                  **kwargs) -> np.ndarray:
    """
    Run the two-stage enhancement pipeline:
      spectral subtraction → Wiener filter → RMS normalise

    All keyword arguments are forwarded to the individual algorithms:
      ss_alpha         (float, default 2.0)   — spectral subtraction strength
      ss_beta          (float, default 0.01)  — spectral floor factor
      noise_frames     (int,   default 15)    — frames used for noise estimation
      wiener_smoothing (float, default 0.98)  — Wiener noise-estimate smoothing
      target_rms       (float, default 0.1)   — normalisation target

    Returns float32 array same length as input.
    """
    enhanced = audio.copy()

    if use_spectral_sub:
        enhanced = spectral_subtraction(
            enhanced, sr,
            alpha=kwargs.get("ss_alpha", 2.0),
            beta=kwargs.get("ss_beta", 0.01),
            noise_frames=kwargs.get("noise_frames", 15),
        )

    if use_wiener:
        enhanced = wiener_filter(
            enhanced, sr,
            noise_frames=kwargs.get("noise_frames", 15),
            smoothing=kwargs.get("wiener_smoothing", 0.98),
        )

    if normalize:
        enhanced = _rms_normalize(enhanced,
                                  target_rms=kwargs.get("target_rms", 0.1))

    return enhanced.astype(np.float32)
