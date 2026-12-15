import numpy as np

from lipreader.faint_whisper import (
    SAMPLE_RATE,
    analyze_whisper_acoustics,
    enhance_faint_whisper,
    score_candidate_acoustics,
    whisper_log_mel,
)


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
