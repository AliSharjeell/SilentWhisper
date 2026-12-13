"""Run the English visual-only Auto-AVSR CTC encoder on CPU."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .assets import MODELS, ensure_models

FPS = 25
SIDE = 88
MAX_FRAMES = 500


def greedy(log_probs: np.ndarray, tokens: list[str]) -> str:
    """Merge adjacent repeats before removing CTC blanks and special symbols."""
    path = log_probs.argmax(axis=-1)
    pieces = []
    last = None
    for token in path:
        if token != last and 1 < token < len(tokens) - 1:
            pieces.append(tokens[token])
        last = token
    return "".join(pieces).replace("▁", " ").strip().lower()


class Reader:
    def __init__(self, threads: int = 4, directory: Path = MODELS):
        ensure_models(directory)
        self.tokens = json.loads((directory / "tokens.json").read_text(encoding="utf-8"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(directory / "lipread_ctc.int8.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def predict(self, crops: np.ndarray) -> np.ndarray:
        if crops.ndim != 3 or crops.shape[1:] != (SIDE, SIDE) or not 1 <= len(crops) <= MAX_FRAMES:
            raise ValueError("Expected 1 to 500 grayscale mouth crops of size 88 x 88")
        x = (crops.astype(np.float32) / 255.0 - 0.421) / 0.165
        return self.session.run(["log_probs"], {"video": x[None, None]})[0]

    def read(self, crops: np.ndarray) -> str:
        return greedy(self.predict(crops), self.tokens)
