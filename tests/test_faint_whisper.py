from typing import ClassVar

import numpy as np

from lipreader.faint_whisper import (
    SAMPLE_RATE,
    WHISPER_EOT,
    WHISPER_NO_TIMESTAMPS,
    FaintWhisperASR,
    FaintWhisperMonitor,
    StreamingResampler,
    analyze_whisper_acoustics,
    enhance_faint_whisper,
    has_repetition_loop,
    score_candidate_acoustics,
    viseme_agreement,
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
    assert has_repetition_loop("thank you thank you thank you")
    assert has_repetition_loop("i want to i want to")
    assert not has_repetition_loop("call me back after lunch")
    # Valid spoken digit codes & intentional doubles are preserved (SW 2.1)
    assert not has_repetition_loop("five five five nine")
    assert not has_repetition_loop("one two one two three")
    assert not has_repetition_loop("very very good")
    r_vis = _FakeReader("hold me back after lunch", -3.0)
    pred3 = Window(
        crops, final=True, audio_hints=(("call me back come come come come", -0.45),)
    ).recognize(r_vis)
    assert pred3.ranked == "hold me back after lunch"


def test_streaming_resampler_suppresses_12khz_alias_and_preserves_speech():
    """SW 2.1 §2: 1s 12 kHz sine at 48 kHz (peak 0.005) in 20 x 50 ms blocks must not alias."""
    in_rate = 48_000
    t = np.arange(in_rate, dtype=np.float64) / float(in_rate)
    tone_12k = (0.005 * np.sin(2.0 * np.pi * 12_000.0 * t)).astype(np.float32)

    monitor = FaintWhisperMonitor(sample_rate=SAMPLE_RATE, max_seconds=5.0)
    block = in_rate // 20  # 50 ms blocks (20 blocks)
    for idx in range(20):
        chunk = tone_12k[idx * block : (idx + 1) * block]
        monitor.push_block(chunk, input_rate=in_rate, end_time=(idx + 1) * 0.05)

    out = monitor.snapshot(1.0)
    assert out.size > SAMPLE_RATE - 100
    # False 3,980 / 4,000 Hz alias peak must be crushed and activity check must stay False.
    spec = np.abs(np.fft.rfft(out)) / max(1, len(out))
    freqs = np.fft.rfftfreq(len(out), d=1.0 / SAMPLE_RATE)
    alias_band = spec[(freqs >= 3500.0) & (freqs <= 4500.0)].max()
    assert alias_band < 1e-4, f"Expected alias suppression, got peak {alias_band}"
    assert not analyze_whisper_acoustics(out).active

    # In-band 2.5 kHz tone must survive cleanly and match one-shot conversion across irregular blocks.
    for rate in (48_000, 44_100):
        n_in = rate // 2
        tt = np.arange(n_in, dtype=np.float64) / float(rate)
        sig = (0.1 * np.sin(2.0 * np.pi * 2500.0 * tt)).astype(np.float32)
        one_shot = StreamingResampler(rate, SAMPLE_RATE).process(sig)
        streamed_resampler = StreamingResampler(rate, SAMPLE_RATE)
        parts = []
        pos = 0
        sizes = [137, 941, 2048, 311, 1600, 777]
        k = 0
        while pos < n_in:
            sz = sizes[k % len(sizes)]
            parts.append(streamed_resampler.process(sig[pos : pos + sz]))
            pos += sz
            k += 1
        streamed = np.concatenate(parts)
        n_cmp = min(len(one_shot), len(streamed))
        assert n_cmp > 7000
        np.testing.assert_allclose(streamed[:n_cmp], one_shot[:n_cmp], atol=1e-5)
        # In-band energy preserved (>70% amplitude in steady state).
        assert float(np.sqrt(np.mean(streamed[500:] ** 2))) > 0.05


def test_monitor_interval_alignment_gaps_and_overflows():
    monitor = FaintWhisperMonitor(sample_rate=SAMPLE_RATE, max_seconds=10.0)
    block = np.full(1600, 0.25, dtype=np.float32)  # 0.1s at 16 kHz
    monitor.push_block(block, input_rate=SAMPLE_RATE, end_time=10.1, overflow=False)
    # 0.2s gap between 10.1 and 10.3
    monitor.push_block(block * 2.0, input_rate=SAMPLE_RATE, end_time=10.4, overflow=True)
    assert monitor.overflows == 1
    assert monitor.gap_count == 1

    pcm, valid = monitor.snapshot_interval(10.0, 10.4)
    assert len(pcm) == 6400
    assert valid[:1600].all()
    assert not valid[1650:4750].any()
    assert valid[4800:].all()
    assert np.isclose(pcm[100], 0.25, atol=1e-4)
    assert np.isclose(pcm[5000], 0.50, atol=1e-4)


def test_whisper_transcribe_detailed_computes_content_only_confidence():
    asr = object.__new__(FaintWhisperASR)
    asr.available = True

    class FakeEnc:
        def run(self, _out, _inp):
            return [np.zeros((1, 10, 384), dtype=np.float32)]

    # Emit one unexpected control token (50362), then 2 content tokens (100, 101), then EOT.
    seq = [WHISPER_NO_TIMESTAMPS, 100, 101, WHISPER_EOT]

    class FakeDec:
        def __init__(self):
            self.step = 0

        def run(self, _out, _inp):
            logits = np.full((1, 51864), -20.0, dtype=np.float32)
            tok = seq[self.step]
            self.step += 1
            logits[0, tok] = 0.0
            if tok == WHISPER_NO_TIMESTAMPS:
                logits[0, 50] = -0.1  # Lower confidence on unexpected control token
            return [logits]

    class FakeTok:
        def decode(self, ids, skip_special_tokens=True):
            assert ids == [WHISPER_NO_TIMESTAMPS, 100, 101]
            return "five five five nine"

    asr.encoder = FakeEnc()
    asr.decoder = FakeDec()
    asr.tokenizer = FakeTok()

    res = asr.transcribe_detailed(np.zeros(SAMPLE_RATE, dtype=np.float32))
    assert res.text == "five five five nine"
    assert res.termination == "eot"
    assert res.unexpected_controls == 1
    assert res.content_tokens == 2
    assert res.confidence > -0.05  # Control token low prob did not pollute content confidence
    assert not res.hit_max_tokens


def test_whisper_kv_cached_decode_advances_positions_and_cache():
    asr = object.__new__(FaintWhisperASR)
    asr.available = True
    asr.kv_cached = True
    asr.decoder = None

    class FakeEnc:
        def run(self, _out, _inp):
            return [np.zeros((1, 1500, 512), dtype=np.float32)]

    seen_positions: list[int] = []
    seen_tokens: list[int] = []

    class FakeInit:
        def run(self, _out, inp):
            assert inp["decoder_input_ids"].tolist() == [[50257, WHISPER_NO_TIMESTAMPS]]
            logits = np.full((1, 51864), -20.0, dtype=np.float32)
            logits[0, 120] = 0.0
            sk = np.zeros((6, 1, 8, 2, 64), dtype=np.float32)
            sv = np.zeros((6, 1, 8, 2, 64), dtype=np.float32)
            ck = np.zeros((6, 1, 8, 1500, 64), dtype=np.float32)
            cv = np.zeros((6, 1, 8, 1500, 64), dtype=np.float32)
            return [logits, sk, sv, ck, cv]

    step_outputs = [121, 122, WHISPER_EOT]

    class FakeStep:
        def __init__(self):
            self.idx = 0

        def run(self, _out, inp):
            tok_in = int(inp["token_id"][0, 0])
            pos_in = int(inp["position_id"][0])
            seen_tokens.append(tok_in)
            seen_positions.append(pos_in)
            assert inp["past_self_k"].shape[3] == pos_in
            nxt_tok = step_outputs[self.idx]
            self.idx += 1
            logits = np.full((1, 51864), -20.0, dtype=np.float32)
            logits[0, nxt_tok] = 0.0
            sk = np.zeros((6, 1, 8, pos_in + 1, 64), dtype=np.float32)
            sv = np.zeros((6, 1, 8, pos_in + 1, 64), dtype=np.float32)
            return [logits, sk, sv]

    class FakeTok:
        def decode(self, ids, skip_special_tokens=True):
            assert ids == [120, 121, 122]
            return "fix the build"

    asr.encoder = FakeEnc()
    asr.decoder_init = FakeInit()
    asr.decoder_step = FakeStep()
    asr.tokenizer = FakeTok()

    res = asr.transcribe_detailed(np.zeros(SAMPLE_RATE, dtype=np.float32))
    assert res.text == "fix the build"
    assert res.termination == "eot"
    assert res.unexpected_controls == 0
    assert res.content_tokens == 3
    assert seen_tokens == [120, 121, 122]
    assert seen_positions == [2, 3, 4]


def test_viseme_agreement_blocks_unrelated_bystander_and_allows_homophene_rescue():
    # Homophene pair shares almost identical lip shapes -> allowed
    assert viseme_agreement("please open the limit", "please open the email") > 0.75
    # Unrelated bystander sentence contradicts visible lip shapes -> blocked
    assert viseme_agreement("please open the email", "where did i put my car keys") < 0.40

    crops = np.zeros((20, 88, 88), dtype=np.uint8)
    r_vis = _FakeReader("please open the email", -2.2)
    # High-confidence unrelated bystander audio MUST be blocked, preserving visible speaker!
    pred_bys = Window(
        crops, final=True, audio_hints=(("where did i put my car keys", -0.10),)
    ).recognize(r_vis)
    assert pred_bys.ranked == "please open the email"
    assert pred_bys.branch == "bystander_blocked"

    # High-confidence homophene audio rescue still succeeds cleanly
    r_uncertain = _FakeReader("please open the limit", -4.8)
    pred_ok = Window(
        crops, final=True, audio_hints=(("please open the email", -0.25),)
    ).recognize(r_uncertain)
    assert pred_ok.ranked == "please open the email"
    assert pred_ok.branch == "boost_audio"
