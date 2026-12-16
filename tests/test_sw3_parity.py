"""Silent Whisper 3 training & export parity fixtures (Milestone A)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from lipreader.faint_whisper import WHISPER_EOT, WHISPER_NO_TIMESTAMPS, WHISPER_SOT
from training.harvest_silent_hf import video_to_crops_25fps
from training.sw3_contracts import (
    PHONEME_TO_ID,
    format_whisper_training_labels,
    min_ctc_frames,
    text_to_phoneme_ids,
    validate_ctc_length,
    verify_whisper_label_parity,
)


def test_whisper_label_shift_matches_desktop_prefix_with_zero_duplicate_controls():
    """SW 3 §Training: ensure shifted decoder_input_ids match desktop [50257, 50362, content...]."""
    # Simulate HuggingFace WhisperTokenizer("hello world").input_ids
    raw_tokenizer_ids = [WHISPER_SOT, WHISPER_NO_TIMESTAMPS, 24912, 995, WHISPER_EOT]
    labels = format_whisper_training_labels(raw_tokenizer_ids)
    assert labels == [WHISPER_NO_TIMESTAMPS, 24912, 995, WHISPER_EOT]

    shifted, clean_labels = verify_whisper_label_parity(labels)
    assert shifted == [WHISPER_SOT, WHISPER_NO_TIMESTAMPS, 24912, 995]
    assert clean_labels == [WHISPER_NO_TIMESTAMPS, 24912, 995, WHISPER_EOT]
    # Position 1 of shifted ([50257, 50362]) directly predicts the first content token (24912)!
    assert shifted[1] == WHISPER_NO_TIMESTAMPS
    assert clean_labels[1] == 24912

    # Old buggy raw tokenizer output MUST be rejected by verify_whisper_label_parity.
    with pytest.raises(ValueError, match="duplicate SOT"):
        verify_whisper_label_parity(raw_tokenizer_ids)

    # Silence negative control -> [50362, 50256], shifted=[50257, 50362] predicting EOT immediately!
    sil_labels = format_whisper_training_labels([WHISPER_SOT, WHISPER_NO_TIMESTAMPS, WHISPER_EOT])
    sil_shifted, sil_clean = verify_whisper_label_parity(sil_labels)
    assert sil_labels == [WHISPER_NO_TIMESTAMPS, WHISPER_EOT]
    assert sil_shifted == [WHISPER_SOT, WHISPER_NO_TIMESTAMPS]
    assert sil_clean[-1] == WHISPER_EOT


def test_ctc_length_validation_accounts_for_adjacent_repeated_tokens():
    # "five five five nine" -> 3 identical tokens need 2 separating blanks: 4 + 2 = 6 frames min.
    seq = [5, 5, 5, 9]
    assert min_ctc_frames(seq) == 6
    assert not validate_ctc_length(seq, 5)
    assert validate_ctc_length(seq, 6)
    assert validate_ctc_length([2, 3, 4, 5], 4)


def test_phoneme_encoder_handles_coding_terms_and_word_boundaries():
    ids = text_to_phoneme_ids("check typescript endpoint")
    assert ids
    assert PHONEME_TO_ID["|"] in ids
    assert all(1 <= pid < len(PHONEME_TO_ID) for pid in ids)
    assert text_to_phoneme_ids("") == []


def test_harvest_silent_hf_preserves_20s_duration_without_240_frame_squash(tmp_path: Path):
    """SW 3 §Preserve time and labels: a 20s 30fps video must yield ~500 frames at 25 Hz, not 240."""
    vid_path = tmp_path / "long_20s.avi"
    fps = 30.0
    n_src = int(fps * 20)
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (128, 128))
    assert writer.isOpened()
    frame = np.full((128, 128, 3), 120, dtype=np.uint8)
    for _ in range(n_src):
        writer.write(frame)
    writer.release()

    class StubTracker:
        eye_vector = None
        offset = None

        def reset(self):
            self.eye_vector = None
            self.offset = None

        def landmarks(self, _frm):
            pts = np.zeros((468, 2), dtype=np.float32)
            pts[33] = [40.0, 50.0]
            pts[133] = [48.0, 50.0]
            pts[362] = [80.0, 50.0]
            pts[263] = [88.0, 50.0]
            pts[2] = [64.0, 64.0]
            pts[[61, 291, 13, 14]] = [[54.0, 82.0], [74.0, 82.0], [64.0, 80.0], [64.0, 84.0]]
            return pts

    crops = video_to_crops_25fps(vid_path, StubTracker())
    assert crops is not None
    assert crops.shape[1:] == (96, 96)
    # 20s * 25 Hz = 500 frames (within ±2 rounding), NOT squashed to 240!
    assert abs(len(crops) - 500) <= 2, f"Expected ~500 frames for 20s video, got {len(crops)}"
