from typing import ClassVar

import numpy as np

from lipreader.faint_whisper import (
    SAMPLE_RATE,
    analyze_whisper_acoustics,
    enhance_faint_whisper,
    has_repetition_loop,
    score_candidate_acoustics,
    whisper_log_mel,
)
from lipreader.stream import Window


def test_enhance_faint_whisper_boosts_high_freq_and_suppresses_hum():
    t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    # Strong 60 Hz hum + faint 3.5 kHz whisper fricative
    hum = 0.05 * np.sin(2 * np.pi * 60.0 * t)
    whisper = 0.002 * np.sin(2 * np.pi * 3500.0 * t)
    enhanced = enhance_faint_whisper(hum + whisper)
    assert enhanced.shape == (SAMPLE_RATE,)
    spec = np.abs(np.fft.rfft(enhanced)) ** 2
    freqs = np.fft.rfftfreq(len(enhanced), d=1.0 / SAMPLE_RATE)
    hum_e = spec[(freqs >= 40) & (freqs <= 90)].sum()
    fric_e = spec[(freqs >= 3000) & (freqs <= 4000)].sum()
    assert fric_e > hum_e * 5.0


def test_faint_whisper_acoustics_disambiguates_homophenes():
    rng = np.random.default_rng(7)
    t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    # Faint high-frequency fricative noise + sharp plosive bursts ("check" / "sip" vs "man" / "ban")
    signal = 0.004 * np.sin(2 * np.pi * 4200.0 * t) + 0.003 * rng.standard_normal(SAMPLE_RATE).astype(np.float32)
    signal[2000:2400] *= 8.0
    signal[8000:8400] *= 8.0
    acoustics = analyze_whisper_acoustics(signal)
    assert acoustics.active
    assert score_candidate_acoustics("sip fast", acoustics) > score_candidate_acoustics("man balm", acoustics)


def test_silence_returns_zero_acoustic_bonus():
    silence = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
    acoustics = analyze_whisper_acoustics(silence)
    assert not acoustics.active
    assert score_candidate_acoustics("hello world", acoustics) == 0.0


def test_whisper_log_mel_shape_and_finite():
    t = np.arange(SAMPLE_RATE * 2, dtype=np.float32) / SAMPLE_RATE
    audio = 0.05 * np.sin(2 * np.pi * 1200.0 * t)
    mel = whisper_log_mel(audio)
    assert mel.shape == (1, 80, 3000)
    assert mel.dtype == np.float32
    assert np.isfinite(mel).all()


class _FakeReader:
    tokens: ClassVar[list[str]] = ["<blank>", "<unk>", "▁yes", "<eos>"]
    attention: ClassVar[object] = object()

    def __init__(self, vis_text: str, vis_score: float):
        self._vis_text = vis_text
        self._vis_score = vis_score

    def predict_features(self, crops):
        t = len(crops)
        lp = np.full((t, 4), -10.0, dtype=np.float32)
        lp[:, 0] = -0.05
        lp[t // 2, 2] = -0.02
        lp[t // 2, 0] = -4.0
        return np.zeros((1, t, 4), dtype=np.float32), lp

    def decode_hybrid(self, _enc, _lp, beam_size=4):
        return [(self._vis_text, self._vis_score)]


def test_calibrated_av_fusion_trusts_confident_whisper_and_ignores_noisy_whisper():
    crops = np.zeros((20, 88, 88), dtype=np.uint8)
    # Uncertain visual ("please open the limit", -4.8 / 4 = -1.2/word) vs confident whisper (-0.25)
    r_uncertain = _FakeReader("please open the limit", -4.8)
    pred = Window(crops, final=True, audio_hints=(("please open the email", -0.25),)).recognize(r_uncertain)
    assert pred.ranked == "please open the email"

    # Confident visual ("yes", -0.5) vs low-confidence noisy whisper ("to kiss", -1.31)
    r_confident = _FakeReader("yes", -0.5)
    pred2 = Window(crops, final=True, audio_hints=(("to kiss", -1.31),)).recognize(r_confident)
    assert pred2.ranked == "yes"

    # Degenerate repetition loop in Whisper ("call me back come come come") is rejected
    assert has_repetition_loop("call me back come come come come")
    assert not has_repetition_loop("call me back after lunch")
    r_vis = _FakeReader("hold me back after lunch", -3.0)
    pred3 = Window(
        crops, final=True, audio_hints=(("call me back come come come come", -0.45),)
    ).recognize(r_vis)
    assert pred3.ranked == "hold me back after lunch"
