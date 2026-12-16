"""Silent Whisper 3 — Time-Aligned Reliability-Gated Audio-Visual Fusion (CPU ONNX).

Combines 25 Hz visual Conformer features (`[1, T_v, 768]`) with 50 Hz Whisper encoder
features (`[1, 2*T_v, D_a]`) using a learned per-frame (40 ms) temporal reliability gate
`g_t in [0, 1]`.

Zero-regression invariant:
  When `aud_enc is None` or `aud_valid` is all zeros (Pure Camera-Only mode or silent mic),
  the fusion gate is identically zero (`g_t == 0.0`) and `fused_feat == vis_feat` bit-for-bit,
  avoiding any ONNX overhead or regression on camera-only lip reading.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .assets import MODELS
from .faint_whisper import SAMPLE_RATE
from .model import FPS


@dataclass(frozen=True)
class AVFusionOutput:
    fused_feat: np.ndarray
    fused_log_probs: np.ndarray | None
    gate: np.ndarray
    used_fusion: bool


def slice_whisper_encoder_for_video(aud_enc: np.ndarray, n_vis_frames: int) -> np.ndarray:
    """Slice or zero-pad 50 Hz Whisper encoder output `[1, T_a, D_a]` to exact `[1, 2*T_v, D_a]`."""
    want_a = max(2, int(n_vis_frames) * 2)
    arr = np.asarray(aud_enc, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    b, t_a, d_a = arr.shape
    if t_a >= want_a:
        return np.ascontiguousarray(arr[:, :want_a, :])
    out = np.zeros((b, want_a, d_a), dtype=np.float32)
    out[:, :t_a, :] = arr
    return out


def build_audio_valid_mask(
    n_vis_frames: int,
    *,
    audio_valid_16k: np.ndarray | None = None,
    acoustics_active: bool = True,
    sample_rate: int = SAMPLE_RATE,
    fps: float = FPS,
) -> np.ndarray:
    """Convert 16 kHz sample-level validity mask into `[1, T_v, 1]` float32 25 Hz frame mask."""
    t_v = max(1, int(n_vis_frames))
    if not acoustics_active:
        return np.zeros((1, t_v, 1), dtype=np.float32)
    if audio_valid_16k is None:
        return np.ones((1, t_v, 1), dtype=np.float32)

    valid = np.asarray(audio_valid_16k, dtype=np.float32).reshape(-1)
    if valid.size == 0:
        return np.zeros((1, t_v, 1), dtype=np.float32)

    samples_per_frame = max(1, round(sample_rate / float(fps)))  # 640 samples @ 16 kHz / 25 fps
    mask = np.zeros(t_v, dtype=np.float32)
    for idx in range(t_v):
        s0 = idx * samples_per_frame
        s1 = min(valid.size, s0 + samples_per_frame)
        if s0 < s1 and float(valid[s0:s1].mean()) >= 0.5:
            mask[idx] = 1.0
    return mask.reshape(1, t_v, 1)


class AVFusionSession:
    """Runs local CPU ONNX `sw3_av_fusion` (~4-5 MB, <5 ms CPU) with zero-overhead camera bypass."""

    def __init__(self, directory: Path = MODELS, threads: int = 4, filename: str | None = None):
        self.available = False
        self.session = None
        self.model_path: Path | None = None
        self.expected_aud_dim: int | None = None

        candidates = (
            [directory / filename]
            if filename
            else [
                directory / "sw3_av_fusion.int8.onnx",
                directory / "sw3_av_fusion.fp32.onnx",
            ]
        )
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            return

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.model_path = path
        for inp in self.session.get_inputs():
            if inp.name == "aud_feat" and len(inp.shape) == 3 and isinstance(inp.shape[2], int):
                self.expected_aud_dim = int(inp.shape[2])
        self.available = True

    def fuse(
        self,
        vis_feat: np.ndarray,
        aud_enc: np.ndarray | None,
        aud_valid: np.ndarray | None = None,
    ) -> AVFusionOutput:
        """Fuse visual `[1, T_v, 768]` and Whisper `[1, T_a, D_a]` features onto the 25 Hz timeline."""
        v = np.asarray(vis_feat, dtype=np.float32)
        t_v = int(v.shape[1])
        zero_gate = np.zeros((1, t_v, 1), dtype=np.float32)

        if not self.available or self.session is None or aud_enc is None:
            return AVFusionOutput(v, None, zero_gate, used_fusion=False)

        if aud_valid is None:
            mask = np.ones((1, t_v, 1), dtype=np.float32)
        else:
            mask = np.asarray(aud_valid, dtype=np.float32).reshape(1, t_v, 1)

        # Mathematical identity bypass when microphone is silent/unavailable across all frames
        if not bool(np.any(mask > 0.0)):
            return AVFusionOutput(v, None, zero_gate, used_fusion=False)

        a_sliced = slice_whisper_encoder_for_video(aud_enc, t_v)
        if self.expected_aud_dim is not None and a_sliced.shape[2] != self.expected_aud_dim:
            return AVFusionOutput(v, None, zero_gate, used_fusion=False)

        fused_feat, fused_lp, gate = self.session.run(
            ["fused_feat", "fused_ctc_log_probs", "gate"],
            {
                "vis_feat": np.ascontiguousarray(v),
                "aud_feat": a_sliced,
                "aud_valid": np.ascontiguousarray(mask),
            },
        )
        return AVFusionOutput(fused_feat, fused_lp, gate, used_fusion=True)
