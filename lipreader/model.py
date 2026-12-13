"""Run the English visual-only Auto-AVSR CTC encoder on CPU."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .adaptation import Adapter
from .assets import MODELS, ensure_models

FPS = 25
SIDE = 88
MAX_FRAMES = 500


@dataclass(frozen=True)
class Word:
    text: str
    frame: int
    score: float


def decode(log_probs: np.ndarray, tokens: list[str]) -> list[Word]:
    """Keep first-piece timestamps so overlapping windows can share context."""
    path = log_probs.argmax(axis=-1)
    words = []
    last = None
    for frame, token in enumerate(path):
        if token != last and 1 < token < len(tokens) - 1:
            piece = tokens[token].lower()
            score = float(np.exp(log_probs[frame, token]))
            if words and not piece.startswith("▁"):
                previous = words.pop()
                words.append(
                    Word(previous.text + piece, previous.frame, min(previous.score, score))
                )
            else:
                words.append(Word(piece.removeprefix("▁"), frame, score))
        last = token
    return [word for word in words if word.text]


def greedy(log_probs: np.ndarray, tokens: list[str]) -> str:
    return " ".join(word.text for word in decode(log_probs, tokens))


class Reader:
    def __init__(self, threads: int = 8, directory: Path = MODELS):
        ensure_models(directory)
        self.tokens = json.loads((directory / "tokens.json").read_text(encoding="utf-8"))
        self.adapter = None
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.spin_duration_us", "1000")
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

    def adapt(self, scores: np.ndarray, crops: np.ndarray) -> np.ndarray:
        if self.adapter is None:
            self.adapter = Adapter(self.tokens)
        return self.adapter(scores, crops)

    def read(self, crops: np.ndarray) -> str:
        return greedy(self.predict(crops), self.tokens)

    def words(self, crops: np.ndarray) -> list[Word]:
        return decode(self.predict(crops), self.tokens)
