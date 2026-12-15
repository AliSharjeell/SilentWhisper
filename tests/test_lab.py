"""Unit tests for the Internal SFT Lab WER helper and silence hallucination gate."""

from typing import ClassVar

import numpy as np

from lipreader.lab import compute_wer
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
