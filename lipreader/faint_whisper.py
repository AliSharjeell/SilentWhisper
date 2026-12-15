"""Optional local Faint Whisper audio-visual fusion (OFF by default).

Inspired by Hirotaka Hiraki, "SilentWhisper: inaudible faint whisper speech input
for silent speech interaction" (CHI EA '25, DOI: 10.1145/3706599.3721185).

Pure webcam mode never opens the microphone. Only when the user explicitly enables
Faint Whisper Boost does this module open a local in-memory 16 kHz audio ring buffer,
apply whisper-band DSP (180 Hz high-pass + 0.95 pre-emphasis for 1.5-6.5 kHz fricatives
and plosives + adaptive soft-knee gain), and fuse acoustic homophene cues (and optional
local ONNX acoustic hypotheses) with visual lip+jaw candidates.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16_000
MAX_SECONDS = 10.0

# High-frequency fricative/plosive letters that produce strong whisper air turbulence
# even when vocal cords are completely silent (distinguishes homophenes like cat/hat, sip/zip, pat/mat).
FRICATIVE_CHARS = frozenset("sfzhxc")
PLOSIVE_CHARS = frozenset("ptk")
NASAL_VOICED_CHARS = frozenset("mnlrvbdg")


@dataclass(frozen=True)
class WhisperAcoustics:
    rms: float
    fricative_ratio: float
    plosive_bursts: float
    active: bool


def enhance_faint_whisper(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Apply whisper-band DSP: DC removal, 180 Hz high-pass, fricative pre-emphasis, soft AGC."""
    if audio.size < 32:
        return np.zeros(0, dtype=np.float32)
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    x = x - float(x.mean())

    # 1st-order high-pass filter (~180 Hz) to strip laptop fan & AC hum
    rc = 1.0 / (2.0 * np.pi * 180.0)
    dt = 1.0 / float(sample_rate)
    alpha = rc / (rc + dt)
    hp = np.empty_like(x)
    hp[0] = x[0]
    # Vectorized approximation via exponential moving average of low-frequency baseline
    # (exact 1st-order IIR in pure NumPy is fast for <=160k samples via chunked loop or FFT)
    freqs = np.fft.rfftfreq(len(x), d=dt)
    spec = np.fft.rfft(x)
    # Smooth high-pass rolloff below 180 Hz + whisper fricative shelf boost (+6 dB in 1.5-6.5 kHz)
    gain = np.where(freqs < 180.0, (freqs / 180.0) ** 2, 1.0)
    whisper_band = (freqs >= 1500.0) & (freqs <= 6500.0)
    gain = np.where(whisper_band, gain * 2.0, gain)
    gain = np.where(freqs > 7500.0, gain * 0.5, gain)
    y = np.fft.irfft(spec * gain, n=len(x)).astype(np.float32)

    # Pre-emphasis + adaptive soft-knee normalization for near-inaudible whispers
    _ = alpha  # keep parameter documented
    y[1:] = y[1:] - 0.92 * y[:-1]
    rms = float(np.sqrt(np.mean(y * y) + 1e-12))
    if rms > 1e-5:
        target_rms = 0.08
        scale = min(40.0, target_rms / rms)
        y = np.tanh(y * scale * 1.5).astype(np.float32)
    return y


def analyze_whisper_acoustics(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> WhisperAcoustics:
    """Measure faint-whisper SNR, high-frequency fricative ratio, and plosive burst density."""
    if audio.size < 400:
        return WhisperAcoustics(0.0, 0.0, 0.0, False)
    enhanced = enhance_faint_whisper(audio, sample_rate)
    raw_rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float32))) + 1e-12))
    spec = np.abs(np.fft.rfft(enhanced)) ** 2
    freqs = np.fft.rfftfreq(len(enhanced), d=1.0 / sample_rate)
    total_e = float(spec.sum()) + 1e-12
    high_e = float(spec[(freqs >= 2000.0) & (freqs <= 6800.0)].sum())
    fricative_ratio = high_e / total_e

    # Short-time energy spikes (20 ms frames) detect unvoiced plosive bursts (p/t/k)
    hop = max(1, sample_rate // 50)
    n_frames = len(enhanced) // hop
    if n_frames >= 3:
        frames = enhanced[: n_frames * hop].reshape(n_frames, hop)
        frame_e = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        median_e = float(np.median(frame_e)) + 1e-6
        plosive_bursts = float(np.mean(frame_e > median_e * 2.2))
    else:
        plosive_bursts = 0.0

    # Active faint whisper if above electronic noise floor and has speech spectral structure
    active = raw_rms > 0.0004 and (fricative_ratio > 0.22 or plosive_bursts > 0.04)
    return WhisperAcoustics(raw_rms, fricative_ratio, plosive_bursts, active)


def score_candidate_acoustics(text: str, acoustics: WhisperAcoustics) -> float:
    """Compute a small bounded log-prob bonus for homophene disambiguation from whisper acoustics."""
    if not acoustics.active or not text:
        return 0.0
    letters = [c for c in text.lower() if c.isalpha()]
    if not letters:
        return 0.0
    n = float(len(letters))
    fric_density = sum(c in FRICATIVE_CHARS for c in letters) / n
    plos_density = sum(c in PLOSIVE_CHARS for c in letters) / n
    voiced_density = sum(c in NASAL_VOICED_CHARS for c in letters) / n

    bonus = 0.0
    # High fricative turbulence in faint whisper favors s/f/sh/z/h words over silent bilabials
    if acoustics.fricative_ratio >= 0.45:
        bonus += 0.35 * (fric_density - 0.15)
    elif acoustics.fricative_ratio <= 0.28:
        bonus += 0.20 * (voiced_density - fric_density)
    # Sharp unvoiced plosive puffs favor p/t/k over b/d/g/m/n homophenes
    if acoustics.plosive_bursts >= 0.12:
        bonus += 0.30 * (plos_density - 0.15)
    return float(np.clip(bonus, -0.25, 0.35))


class FaintWhisperMonitor:
    """In-memory 16 kHz local microphone ring buffer; never writes audio to disk."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, max_seconds: float = MAX_SECONDS):
        self.sample_rate = sample_rate
        self.max_samples = int(sample_rate * max_seconds)
        self._lock = threading.Lock()
        self._chunks: deque[np.ndarray] = deque()
        self._buffered = 0
        self._stream = None

    def start(self) -> bool:
        try:
            import sounddevice as sd

            def callback(indata, _frames, _time, _status):
                mono = np.asarray(indata[:, 0], dtype=np.float32).copy()
                with self._lock:
                    self._chunks.append(mono)
                    self._buffered += len(mono)
                    while self._buffered > self.max_samples and self._chunks:
                        dropped = self._chunks.popleft()
                        self._buffered -= len(dropped)

            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=800,
                callback=callback,
            )
            self._stream.start()
            return True
        except (OSError, RuntimeError, ImportError):
            self._stream = None
            return False

    def snapshot(self, seconds: float) -> np.ndarray:
        want = min(self.max_samples, max(0, round(seconds * self.sample_rate)))
        if want == 0:
            return np.zeros(0, dtype=np.float32)
        with self._lock:
            if not self._chunks:
                return np.zeros(0, dtype=np.float32)
            full = np.concatenate(list(self._chunks))
        return full[-want:] if len(full) > want else full

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except (OSError, RuntimeError):
                self._stream = None
            self._stream = None
        with self._lock:
            self._chunks.clear()
            self._buffered = 0
