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

import re
import threading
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


def has_repetition_loop(text: str) -> bool:
    """Detect degenerate Whisper greedy decode loops like 'come come come come'."""
    words = text.split()
    if len(words) < 3:
        return False
    for i in range(len(words) - 2):
        if words[i] == words[i + 1] == words[i + 2]:
            return True
    return any(words[i : i + 2] == words[i + 2 : i + 4] for i in range(len(words) - 3))
MAX_SECONDS = 25.0
WHISPER_SOT = 50257
WHISPER_NO_TIMESTAMPS = 50362
WHISPER_EOT = 50256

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

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        max_seconds: float = MAX_SECONDS,
        device: str | int | None = None,
    ):
        self.sample_rate = sample_rate
        self.max_samples = int(sample_rate * max_seconds)
        self.device = device
        self._lock = threading.Lock()
        self._chunks: deque[np.ndarray] = deque()
        self._buffered = 0
        self._stream = None

    def _open_stream(self, sd, device_index: int | None, input_rate: int):
        ratio = input_rate / float(self.sample_rate)

        def callback(indata, _frames, _time, _status):
            mono = np.asarray(indata[:, 0], dtype=np.float32)
            if input_rate != self.sample_rate and mono.size > 1:
                out_len = max(1, round(mono.size / ratio))
                xp = np.linspace(0.0, 1.0, mono.size, dtype=np.float32)
                xnew = np.linspace(0.0, 1.0, out_len, dtype=np.float32)
                mono = np.interp(xnew, xp, mono).astype(np.float32)
            else:
                mono = mono.copy()
            with self._lock:
                self._chunks.append(mono)
                self._buffered += len(mono)
                while self._buffered > self.max_samples and self._chunks:
                    dropped = self._chunks.popleft()
                    self._buffered -= len(dropped)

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
                    except (OSError, RuntimeError, ValueError):
                        self._stream = None
            return False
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
    """Runs our local 39M INT8 ONNX Faint-Whisper-Tiny acoustic model (~40 MB, ~45 ms CPU)."""

    def __init__(self, directory: Path = MODELS, threads: int = 4):
        enc_path = directory / "sw2_faint_whisper_encoder.int8.onnx"
        dec_path = directory / "sw2_faint_whisper_decoder.int8.onnx"
        tok_path = directory / "faint_whisper_tokenizer.json"
        self.available = enc_path.is_file() and dec_path.is_file() and tok_path.is_file()
        self.encoder = None
        self.decoder = None
        self.tokenizer: Tokenizer | None = None
        if not self.available:
            return
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.encoder = ort.InferenceSession(str(enc_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.decoder = ort.InferenceSession(str(dec_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(tok_path))

    def transcribe(self, audio: np.ndarray, max_tokens: int = 96) -> tuple[str, float]:
        """Return (transcript, mean_logprob) from raw 16 kHz audio via Faint-Whisper DSP + ONNX."""
        if not self.available or self.encoder is None or self.decoder is None or self.tokenizer is None:
            return "", -10.0
        enhanced = enhance_faint_whisper(audio, SAMPLE_RATE)
        mel = whisper_log_mel(enhanced)
        enc_out = self.encoder.run(["encoder_hidden_states"], {"input_features": mel})[0]

        ids = [WHISPER_SOT, WHISPER_NO_TIMESTAMPS]
        logps: list[float] = []
        for _ in range(max_tokens):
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
                break
            # Break degenerate token repetition loops early
            if len(ids) >= 4 and tok == ids[-1] == ids[-2]:
                return "", -10.0
            logps.append(float(logits[tok]) - lse)
            ids.append(tok)

        raw = self.tokenizer.decode(ids[2:], skip_special_tokens=True).strip().lower()
        clean = " ".join(re.sub(r"[^a-z0-9'\s]", " ", raw).split())
        if has_repetition_loop(clean):
            return "", -10.0
        conf = float(np.mean(logps)) if logps else -10.0
        return clean, conf
