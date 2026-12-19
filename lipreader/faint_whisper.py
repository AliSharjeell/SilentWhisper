"""Local Faint Whisper audio-visual fusion (ON by default, toggleable off for camera-only mode).

Inspired by Hirotaka Hiraki, "SilentWhisper: inaudible faint whisper speech input
for silent speech interaction" (CHI EA '25, DOI: 10.1145/3706599.3721185).

When Faint Whisper Boost is turned off, pure webcam mode never opens the microphone.
When enabled, this module opens a local in-memory 16 kHz audio ring buffer (never saved
to disk), applies whisper-band DSP (180 Hz high-pass + 0.92 pre-emphasis for 1.5-6.5 kHz
fricatives and plosives + adaptive soft-knee gain), and fuses acoustic homophene cues and
local 39M INT8 Faint-Whisper-Tiny hypotheses with visual lip+jaw candidates.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .assets import MODELS
from .devices import resolve_microphone_device

SAMPLE_RATE = 16_000
MAX_SECONDS = 30.0
WHISPER_SOT = 50257
WHISPER_NO_TIMESTAMPS = 50362
WHISPER_EOT = 50256

_DIGIT_WORDS = frozenset(
    {
        "zero",
        "oh",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
    }
)


def has_repetition_loop(text: str) -> bool:
    """Detect degenerate Whisper greedy decode loops while preserving valid spoken codes.

    Allows legitimate repeated digits ("five five five nine", "one two one two three") and
    intentional double words ("very very good"), while rejecting runaway decoder loops
    ("come come come come", "thank you thank you thank you", repeated 3-word phrases).
    """
    words = text.split()
    if len(words) < 3:
        return False
    # 4+ identical consecutive words is always a loop (including digits).
    for i in range(len(words) - 3):
        if words[i] == words[i + 1] == words[i + 2] == words[i + 3]:
            return True
    # 3 consecutive identical non-digit words (e.g. "come come come") is a greedy loop.
    for i in range(len(words) - 2):
        if words[i] == words[i + 1] == words[i + 2] and words[i] not in _DIGIT_WORDS:
            return True
    # 3+ consecutive repeats of a 2-word phrase ("thank you thank you thank you").
    for i in range(len(words) - 5):
        if words[i : i + 2] == words[i + 2 : i + 4] == words[i + 4 : i + 6]:
            return True
    # Back-to-back repeat of a 3+ word phrase ("i want to i want to").
    for n in (3, 4):
        for i in range(len(words) - 2 * n + 1):
            if words[i : i + n] == words[i + n : i + 2 * n]:
                return True
    # Non-digit bigram repeated back-to-back when it dominates a short utterance (4 words).
    return bool(
        len(words) == 4 and words[:2] == words[2:4] and not all(w in _DIGIT_WORDS for w in words)
    )


@dataclass(frozen=True)
class WhisperResult:
    text: str
    confidence: float
    termination: str = "eot"
    content_tokens: int = 0
    unexpected_controls: int = 0
    hit_max_tokens: bool = False
    verified_prefix: str = ""

# High-frequency fricative/plosive letters that produce strong whisper air turbulence
# even when vocal cords are completely silent (distinguishes homophenes like cat/hat, sip/zip, pat/mat).
FRICATIVE_CHARS = frozenset("sfzhxc")
PLOSIVE_CHARS = frozenset("ptk")
NASAL_VOICED_CHARS = frozenset("mnlrvbdg")

# 8-class English articulator/viseme map (groups visually indistinguishable homophenes together
# while separating unrelated bystander sentences by ~0.50 normalized edit similarity).
_VISEME_CLASSES: dict[str, str] = {
    **dict.fromkeys("pbm", "B"),
    **dict.fromkeys("fv", "F"),
    **dict.fromkeys("wouq", "W"),
    **dict.fromkeys("iy", "I"),
    **dict.fromkeys("ae", "E"),
    **dict.fromkeys("szcx", "S"),
    **dict.fromkeys("tdnlr", "T"),
    **dict.fromkeys("kghj", "K"),
}


def viseme_signature(text: str) -> str:
    """Map English text to its collapsed 8-class articulator/viseme sequence."""
    out: list[str] = []
    for ch in text.lower():
        cls = _VISEME_CLASSES.get(ch)
        if cls and (not out or out[-1] != cls):
            out.append(cls)
    return "".join(out)


def viseme_agreement(vis_text: str, audio_text: str) -> float:
    """Normalized viseme similarity in [0.0, 1.0] to verify audio matches the visible lips."""
    va = viseme_signature(vis_text)
    vb = viseme_signature(audio_text)
    if not va or not vb:
        return 0.0
    n, m = len(va), len(vb)
    prev = list(range(m + 1))
    for i, ca in enumerate(va, 1):
        curr = [i] + [0] * m
        for j, cb in enumerate(vb, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = curr
    return 1.0 - prev[-1] / float(max(n, m))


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


class StreamingResampler:
    """Continuous anti-aliased mono FIR resampler preserving filter & phase state across blocks."""

    def __init__(self, input_rate: int, target_rate: int = SAMPLE_RATE):
        self.input_rate = int(input_rate)
        self.target_rate = int(target_rate)
        self.ratio = self.input_rate / float(self.target_rate)
        self._phase = 0.0
        self._has_carry = False
        self._carry_y = 0.0
        if self.input_rate == self.target_rate:
            self._kernel: np.ndarray | None = None
            self._hist = np.zeros(0, dtype=np.float32)
            self.delay_seconds = 0.0
        else:
            # Windowed-sinc low-pass filter strictly below target Nyquist to crush aliasing
            # (e.g. >70 dB attenuation at 12 kHz for 48 kHz -> 16 kHz conversion).
            cutoff = 0.43 * min(self.input_rate, self.target_rate) / float(self.input_rate)
            half = max(31, round(16.0 * max(1.0, self.ratio)))
            taps = 2 * half + 1
            n = np.arange(taps, dtype=np.float64) - half
            sinc = 2.0 * cutoff * np.sinc(2.0 * cutoff * n)
            window = np.blackman(taps)
            kernel = sinc * window
            kernel /= kernel.sum()
            self._kernel = kernel.astype(np.float32)
            self._hist = np.zeros(taps - 1, dtype=np.float32)
            self.delay_seconds = half / float(self.input_rate)

    def reset(self) -> None:
        self._phase = 0.0
        self._has_carry = False
        self._carry_y = 0.0
        if self._kernel is not None:
            self._hist.fill(0.0)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        """Convert one mono input block to target_rate while maintaining exact phase continuity."""
        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return np.zeros(0, dtype=np.float32)
        if self._kernel is None:
            return x.copy()

        buf = np.concatenate((self._hist, x))
        # Kernel is symmetric, so valid-mode convolution equals causal FIR filtering.
        filtered = np.convolve(buf, self._kernel, mode="valid").astype(np.float32, copy=False)
        self._hist = buf[-(len(self._kernel) - 1) :].copy()

        if self._has_carry:
            y_ext = np.empty(filtered.size + 1, dtype=np.float32)
            y_ext[0] = self._carry_y
            y_ext[1:] = filtered
        else:
            y_ext = filtered
            self._has_carry = True

        span = y_ext.size - 1
        if span <= 0:
            self._carry_y = float(y_ext[-1])
            return np.zeros(0, dtype=np.float32)

        if self._phase < span:
            count = math.floor((span - 1e-12 - self._phase) / self.ratio) + 1
            pos = self._phase + np.arange(count, dtype=np.float64) * self.ratio
            # Guard against rare float boundary landing exactly on span.
            pos = pos[pos < span]
            if pos.size > 0:
                idx = np.floor(pos).astype(np.int64)
                frac = (pos - idx).astype(np.float32)
                out = ((1.0 - frac) * y_ext[idx] + frac * y_ext[idx + 1]).astype(np.float32)
                self._phase = float(pos[-1] + self.ratio - span)
            else:
                out = np.zeros(0, dtype=np.float32)
                self._phase -= span
        else:
            out = np.zeros(0, dtype=np.float32)
            self._phase -= span

        self._carry_y = float(y_ext[-1])
        return out


class FaintWhisperMonitor:
    """In-memory 16 kHz local microphone ring buffer anchored to a monotonic clock.

    Never writes audio to disk. Supports exact interval extraction aligned to the video clock,
    anti-aliased continuous resampling, overflow tracking, and validity masks across gaps.
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        max_seconds: float = MAX_SECONDS,
        device: str | int | None = None,
        clock=time.perf_counter,
    ):
        self.sample_rate = sample_rate
        self.max_samples = int(sample_rate * max_seconds)
        self.device = device
        self._clock = clock
        self._lock = threading.Lock()
        # Each segment: (start_time_s, end_time_s, pcm_16k)
        self._segments: deque[tuple[float, float, np.ndarray]] = deque()
        self._buffered = 0
        self._stream = None
        self._resampler: StreamingResampler | None = None
        self.input_rate: int = sample_rate
        self.overflows: int = 0
        self.gap_count: int = 0
        self._last_end_time: float | None = None
        self.last_error: str = ""

    def push_block(
        self,
        indata: np.ndarray,
        *,
        input_rate: int | None = None,
        end_time: float | None = None,
        overflow: bool = False,
    ) -> np.ndarray:
        """Process one captured audio block into the timestamped 16 kHz ring buffer."""
        rate = int(input_rate or self.input_rate or self.sample_rate)
        if self._resampler is None or self._resampler.input_rate != rate:
            self._resampler = StreamingResampler(rate, self.sample_rate)
            self.input_rate = rate

        arr = np.asarray(indata, dtype=np.float32)
        mono_in = arr[:, 0] if arr.ndim >= 2 else arr.reshape(-1)
        out = self._resampler.process(mono_in)
        now = float(self._clock()) if end_time is None else float(end_time)
        # Compensate for the causal FIR group delay so timestamps stay aligned with video frames.
        t_end = now - self._resampler.delay_seconds
        dur = out.size / float(self.sample_rate)
        t_start = t_end - dur

        with self._lock:
            if overflow:
                self.overflows += 1
            if out.size > 0:
                if self._last_end_time is not None and (t_start - self._last_end_time) > 0.15:
                    self.gap_count += 1
                self._last_end_time = t_end
                self._segments.append((t_start, t_end, out))
                self._buffered += out.size
                while self._buffered > self.max_samples and self._segments:
                    _, _, dropped = self._segments.popleft()
                    self._buffered -= dropped.size
        return out

    def _open_stream(self, sd, device_index: int | None, input_rate: int):
        self._resampler = StreamingResampler(input_rate, self.sample_rate)
        self.input_rate = input_rate

        def callback(indata, _frames, _time_info, status):
            overflow = bool(getattr(status, "input_overflow", False)) if status else False
            self.push_block(
                indata,
                input_rate=input_rate,
                end_time=float(self._clock()),
                overflow=overflow,
            )

        blocksize = max(256, round(input_rate * 0.05))
        stream = sd.InputStream(
            device=device_index,
            samplerate=input_rate,
            channels=1,
            dtype="float32",
            blocksize=blocksize,
            callback=callback,
        )
        stream.start()
        return stream

    def start(self) -> bool:
        self.last_error = ""
        try:
            import sounddevice as sd

            if isinstance(self.device, int):
                device_index: int | None = self.device
            elif isinstance(self.device, str) and self.device.strip():
                device_index = resolve_microphone_device(self.device)
            else:
                device_index = None

            # Try requested device (then OS default fallback if unplugged/busy)
            candidates: list[int | None] = [device_index]
            if device_index is not None:
                candidates.append(None)

            for cand in candidates:
                rates = [self.sample_rate]
                with suppress(Exception):
                    info = sd.query_devices(cand, "input")
                    native = round(float(info.get("default_samplerate", 0)))
                    if native > 0 and native not in rates:
                        rates.append(native)
                for rate in rates:
                    try:
                        self._stream = self._open_stream(sd, cand, rate)
                        return True
                    except (OSError, RuntimeError, ValueError) as exc:
                        self.last_error = str(exc)
                        self._stream = None
            return False
        except (OSError, RuntimeError, ImportError) as exc:
            self.last_error = str(exc)
            self._stream = None
            return False

    def snapshot_interval(
        self, start_time: float, end_time: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract exact 16 kHz samples and boolean validity mask for [start_time, end_time]."""
        if end_time <= start_time:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=bool)
        n_want = min(self.max_samples, max(1, round((end_time - start_time) * self.sample_rate)))
        out = np.zeros(n_want, dtype=np.float32)
        valid = np.zeros(n_want, dtype=bool)
        with self._lock:
            segments = list(self._segments)
        for seg_start, seg_end, pcm in segments:
            if seg_end <= start_time or seg_start >= end_time or pcm.size == 0:
                continue
            ov_start = max(start_time, seg_start)
            ov_end = min(end_time, seg_end)
            if ov_end <= ov_start:
                continue
            src_i0 = max(0, min(pcm.size, round((ov_start - seg_start) * self.sample_rate)))
            dst_i0 = max(0, min(n_want, round((ov_start - start_time) * self.sample_rate)))
            count = min(
                pcm.size - src_i0,
                n_want - dst_i0,
                max(0, round((ov_end - ov_start) * self.sample_rate)),
            )
            if count > 0:
                out[dst_i0 : dst_i0 + count] = pcm[src_i0 : src_i0 + count]
                valid[dst_i0 : dst_i0 + count] = True
        return out, valid

    def snapshot(self, seconds: float) -> np.ndarray:
        want = min(self.max_samples, max(0, round(seconds * self.sample_rate)))
        if want == 0:
            return np.zeros(0, dtype=np.float32)
        with self._lock:
            if not self._segments:
                return np.zeros(0, dtype=np.float32)
            full = np.concatenate([seg[2] for seg in self._segments])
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
            self._segments.clear()
            self._buffered = 0
            self._last_end_time = None
            if self._resampler is not None:
                self._resampler.reset()


def _mel_filterbank(sr: int = SAMPLE_RATE, n_fft: int = 400, n_mels: int = 80) -> np.ndarray:
    """Slaney-style 80-bin mel filterbank matching OpenAI Whisper feature extractor."""
    f_min, f_max = 0.0, sr / 2.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0

    def hz_to_mel(hz):
        hz = np.asarray(hz, dtype=np.float64)
        return np.where(
            hz >= min_log_hz,
            min_log_mel + np.log(np.maximum(hz, min_log_hz) / min_log_hz) / logstep,
            (hz - f_min) / f_sp,
        )

    def mel_to_hz(mels):
        mels = np.asarray(mels, dtype=np.float64)
        return np.where(mels >= min_log_mel, min_log_hz * np.exp(logstep * (mels - min_log_mel)), f_min + f_sp * mels)

    m_min, m_max = float(hz_to_mel(f_min)), float(hz_to_mel(f_max))
    m_pts = np.linspace(m_min, m_max, n_mels + 2)
    f_pts = mel_to_hz(m_pts)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    weights = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = f_pts[i], f_pts[i + 1], f_pts[i + 2]
        lower = (fft_freqs - left) / max(center - left, 1e-12)
        upper = (right - fft_freqs) / max(right - center, 1e-12)
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
        # Slaney area normalization
        weights[i] *= 2.0 / max(right - left, 1e-12)
    return weights


_MEL_FILTERS: np.ndarray | None = None


def whisper_log_mel(audio: np.ndarray, n_frames: int = 3000) -> np.ndarray:
    """Compute [1, 80, 3000] OpenAI Whisper log-Mel spectrogram in pure NumPy."""
    global _MEL_FILTERS
    if _MEL_FILTERS is None:
        _MEL_FILTERS = _mel_filterbank()

    n_samples = n_frames * 160
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(x) >= n_samples:
        x = x[:n_samples]
    else:
        x = np.pad(x, (0, n_samples - len(x)))

    # Center-padded STFT (n_fft=400, hop=160, Hann window)
    padded = np.pad(x, (200, 200), mode="reflect")
    win = np.hanning(400).astype(np.float32)
    strides = (padded.strides[0] * 160, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(padded, shape=(n_frames, 400), strides=strides)
    mag2 = np.abs(np.fft.rfft(frames * win, axis=1)) ** 2  # [3000, 201]
    mel = _MEL_FILTERS @ mag2.T  # [80, 3000]
    log_spec = np.log10(np.maximum(mel, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec[None, :, :].astype(np.float32)


class FaintWhisperASR:
    """Runs our local INT8 ONNX Faint-Whisper acoustic model (SW3 KV-cached or SW2 legacy)."""

    def __init__(
        self,
        directory: Path = MODELS,
        threads: int = 4,
        model_prefix: str | None = None,
        model_id: str | None = None,
    ):
        self.available = False
        self.kv_cached = False
        self.backend_name = "unavailable"
        self.encoder = None
        self.decoder = None
        self.decoder_init = None
        self.decoder_step = None
        self.tokenizer: Tokenizer | None = None

        # Silent Whisper 1 is pure camera-only (never loads Whisper acoustic weights).
        if model_id == "sw1":
            return

        tok_candidates = [
            directory / "faint_whisper_tokenizer.json",
            directory / "tokenizer.json",
        ]
        tok_path = next((p for p in tok_candidates if p.is_file()), None)
        if tok_path is None:
            return

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1

        # 1. Explicit model_id or model_prefix routing for SW3 KV-cached Whisper ONNX
        if model_prefix:
            kv_prefixes: list[str] = [model_prefix]
        elif model_id in ("sw35", "sw3-pro"):
            kv_prefixes = ["sw3_small_en"]
        elif model_id == "sw3-flash":
            kv_prefixes = ["sw3_base_en"]
        elif model_id == "sw2":
            kv_prefixes = []
        else:
            kv_prefixes = ["sw3_small_en", "sw3_base_en", "sw3_faint_whisper"]

        for pref in kv_prefixes:
            enc_p = directory / f"{pref}_encoder.int8.onnx"
            init_p = directory / f"{pref}_decoder_init.int8.onnx"
            step_p = directory / f"{pref}_decoder_step.int8.onnx"
            if enc_p.is_file() and init_p.is_file() and step_p.is_file():
                self.encoder = ort.InferenceSession(str(enc_p), sess_options=opts, providers=["CPUExecutionProvider"])
                self.decoder_init = ort.InferenceSession(
                    str(init_p), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self.decoder_step = ort.InferenceSession(
                    str(step_p), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self.tokenizer = Tokenizer.from_file(str(tok_path))
                self.kv_cached = True
                self.backend_name = f"{pref}_kv"
                self.available = True
                return

        if model_prefix is not None or model_id in ("sw35", "sw3-pro", "sw3-flash"):
            return

        # 2. SW2 legacy full-recompute Whisper ONNX
        enc_path = directory / "sw2_faint_whisper_encoder.int8.onnx"
        dec_path = directory / "sw2_faint_whisper_decoder.int8.onnx"
        if enc_path.is_file() and dec_path.is_file():
            self.encoder = ort.InferenceSession(str(enc_path), sess_options=opts, providers=["CPUExecutionProvider"])
            self.decoder = ort.InferenceSession(str(dec_path), sess_options=opts, providers=["CPUExecutionProvider"])
            self.tokenizer = Tokenizer.from_file(str(tok_path))
            self.kv_cached = False
            self.backend_name = "sw2_legacy"
            self.available = True

    def encode_audio(self, audio: np.ndarray) -> np.ndarray | None:
        """Run whisper-band DSP + Whisper encoder once, returning [1, 1500, D_a] hidden states."""
        if not self.available or self.encoder is None:
            return None
        enhanced = enhance_faint_whisper(audio, SAMPLE_RATE)
        mel = whisper_log_mel(enhanced)
        return self.encoder.run(["encoder_hidden_states"], {"input_features": mel})[0]

    def transcribe_from_encoder(self, enc_out: np.ndarray, max_tokens: int = 96) -> WhisperResult:
        """Decode from precomputed Whisper encoder hidden states (supports SW3 KV-cache & SW2 legacy)."""
        use_kv = bool(getattr(self, "kv_cached", False))
        if not self.available or self.tokenizer is None:
            return WhisperResult("", -10.0, termination="unavailable")
        if use_kv and (self.decoder_init is None or self.decoder_step is None):
            return WhisperResult("", -10.0, termination="unavailable")
        if not use_kv and self.decoder is None:
            return WhisperResult("", -10.0, termination="unavailable")

        ids = [WHISPER_SOT, WHISPER_NO_TIMESTAMPS]
        content_logps: list[float] = []
        unexpected_controls = 0
        termination = "max_tokens"

        sk = sv = ck = cv = None
        logits = None
        if use_kv:
            logits_arr, sk, sv, ck, cv = self.decoder_init.run(
                None,
                {
                    "decoder_input_ids": np.asarray([ids], dtype=np.int64),
                    "encoder_hidden_states": enc_out,
                },
            )
            logits = logits_arr[0]

        for step_idx in range(max_tokens):
            if use_kv:
                if step_idx > 0:
                    logits_arr, sk, sv = self.decoder_step.run(
                        None,
                        {
                            "token_id": np.asarray([[ids[-1]]], dtype=np.int64),
                            "position_id": np.asarray([len(ids) - 1], dtype=np.int64),
                            "past_self_k": sk,
                            "past_self_v": sv,
                            "cross_k": ck,
                            "cross_v": cv,
                        },
                    )
                    logits = logits_arr[0]
            else:
                dec_in = np.asarray([ids], dtype=np.int64)
                logits = self.decoder.run(
                    ["logits"],
                    {"decoder_input_ids": dec_in, "encoder_hidden_states": enc_out},
                )[0][0]

            # Stable log-softmax of winning token
            m = float(logits.max())
            lse = m + float(np.log(np.sum(np.exp(np.clip(logits - m, -80.0, 0.0)))))
            tok = int(logits.argmax())
            if tok == WHISPER_EOT:
                termination = "eot"
                break
            # Break degenerate 4-token runaway repetition loops early while keeping triple digits.
            if len(ids) >= 5 and tok == ids[-1] == ids[-2] == ids[-3]:
                prefix_raw = self.tokenizer.decode(ids[2:-3], skip_special_tokens=True).strip().lower()
                prefix_clean = " ".join(re.sub(r"[^a-z0-9'\s]", " ", prefix_raw).split())
                return WhisperResult(
                    "",
                    -10.0,
                    termination="repetition_loop",
                    content_tokens=len(content_logps),
                    unexpected_controls=unexpected_controls,
                    verified_prefix=prefix_clean,
                )
            if tok >= WHISPER_EOT:
                unexpected_controls += 1
            else:
                content_logps.append(float(logits[tok]) - lse)
            ids.append(tok)

        raw = self.tokenizer.decode(ids[2:], skip_special_tokens=True).strip().lower()
        clean = " ".join(re.sub(r"[^a-z0-9'\s]", " ", raw).split())
        if has_repetition_loop(clean):
            return WhisperResult(
                "",
                -10.0,
                termination="repetition_loop",
                content_tokens=len(content_logps),
                unexpected_controls=unexpected_controls,
            )
        conf = float(np.mean(content_logps)) if content_logps else -10.0
        return WhisperResult(
            clean,
            conf,
            termination=termination,
            content_tokens=len(content_logps),
            unexpected_controls=unexpected_controls,
            hit_max_tokens=termination == "max_tokens",
        )

    def transcribe_detailed(self, audio: np.ndarray, max_tokens: int = 96) -> WhisperResult:
        """Return structured WhisperResult with content-only confidence and termination telemetry."""
        enc_out = self.encode_audio(audio)
        if enc_out is None:
            return WhisperResult("", -10.0, termination="unavailable")
        return self.transcribe_from_encoder(enc_out, max_tokens=max_tokens)

    def transcribe(self, audio: np.ndarray, max_tokens: int = 96) -> tuple[str, float]:
        """Return (transcript, mean_logprob) from raw 16 kHz audio via Faint-Whisper DSP + ONNX."""
        res = self.transcribe_detailed(audio, max_tokens=max_tokens)
        return res.text, res.confidence
