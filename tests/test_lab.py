"""Unit tests for the Internal SFT Lab WER helper and silence hallucination gate."""

from typing import ClassVar

import numpy as np

from lipreader.faint_whisper import SAMPLE_RATE
from lipreader.lab import chunk_synchronized_take, compute_wer
from lipreader.model import FPS
from lipreader.stream import Window


class _DummyAttention:
    pass


class _SilentHybridReader:
    tokens: ClassVar[list[str]] = ["<blank>", "<unk>", "▁hello", "<eos>"]
    attention = _DummyAttention()

    def predict_features(self, crops):
        t = len(crops)
        enc = np.zeros((1, t, 4), dtype=np.float32)
        lp = np.full((t, 4), -10.0, dtype=np.float32)
        lp[:, 0] = -0.01  # All blank frames (no speech)
        return enc, lp

    def decode_hybrid(self, _enc, _lp, beam_size=4):
        return [("and i'm going to tell you i don't know", -2.5)]


def test_compute_wer_speech_and_silence():
    assert compute_wer("hello world", "hello world") == (0.0, 0, 2)
    assert compute_wer("hello world", "hello there") == (50.0, 1, 2)
    assert compute_wer("", "") == (0.0, 0, 0)
    assert compute_wer("", "i don't know")[0] == 300.0


def test_silence_gate_blocks_attention_hallucination():
    crops = np.zeros((25, 88, 88), dtype=np.uint8)
    pred = Window(crops, final=True).recognize(_SilentHybridReader())
    assert pred.raw == ""
    assert pred.ranked == ""


def test_long_synchronized_take_chunking_across_20_25_30_60_seconds():
    """SW 2.1 §2: unblock 20s, 25s, 30s, and 60s lab takes with exact 1:1 visual & audio ownership."""
    for seconds in (19, 21, 26, 31, 60):
        n_frames = seconds * FPS
        n_audio = seconds * SAMPLE_RATE
        crops = np.arange(n_frames, dtype=np.int32)[:, None, None]
        crops = np.broadcast_to(crops % 256, (n_frames, 88, 88)).astype(np.uint8).copy()
        sample_times = np.arange(n_frames, dtype=np.float64) / float(FPS)
        pcm = np.arange(n_audio, dtype=np.float32)

        chunks = chunk_synchronized_take(crops, sample_times, pcm)
        assert all(len(c["crops"]) <= 160 for c in chunks)
        # Every visual tick owned exactly once in order (1,500 ticks for 60s).
        owned_frames = []
        expected_own = 0
        for ch in chunks:
            assert ch["own_start"] == expected_own
            expected_own = ch["own_stop"]
            owned_slice = ch["crops"][ch["local_start"] : ch["local_stop"], 0, 0]
            owned_frames.append(owned_slice)
            # Audio slice starts at chunk abs_start timestamp and spans chunk length.
            expected_a0 = round(ch["abs_start"] / float(FPS) * SAMPLE_RATE)
            assert ch["audio"] is not None and len(ch["audio"]) > 0
            assert abs(float(ch["audio"][0]) - expected_a0) <= 1.0
        assert expected_own == n_frames
        np.testing.assert_array_equal(np.concatenate(owned_frames), np.arange(n_frames) % 256)
