"""Run the English visual-only Auto-AVSR CTC encoder on CPU."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .adaptation import Adapter
from .assets import MODELS, ensure_models
from .attention import AttentionDecoder, Hypothesis

FPS = 25
SIDE = 88
MAX_FRAMES = 500


@dataclass(frozen=True)
class Word:
    text: str
    frame: int
    score: float


def ctc_collapsed_tokens(log_probs: np.ndarray, tokens: list[str]) -> tuple[int, ...]:
    """Return collapsed non-blank, non-control CTC greedy token IDs for exact rescoring."""
    path = log_probs.argmax(axis=-1)
    eos = len(tokens) - 1
    out: list[int] = []
    last = None
    for token in path:
        tok_i = int(token)
        if tok_i != last and 1 < tok_i < eos:
            out.append(tok_i)
        last = tok_i
    return tuple(out)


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
    def __init__(self, threads: int = 8, directory: Path = MODELS, model_id: str | None = None):
        sw3_encoder = directory / "sw3_encoder_ctc.int8.onnx"
        sw3_decoder = directory / "sw3_decoder_attn.int8.onnx"
        sw2_encoder = directory / "sw2_encoder_ctc.int8.onnx"
        sw2_decoder = directory / "sw2_decoder_attn.int8.onnx"
        sw1_encoder = directory / "lipread_ctc.int8.onnx"

        sw35 = directory / "sw35_encoder_ctc.int8.onnx"
        if model_id is None and (sw35.is_file() or not any(p.is_file() for p in (sw3_encoder,sw2_encoder,sw1_encoder))):
            model_id = "sw35"
        if model_id == "sw35":
            encoder_path = sw35
            decoder_path = directory / "sw35_decoder_attn.int8.onnx"
            if not encoder_path.is_file() or not decoder_path.is_file():
                ensure_models(directory, model_id=model_id)
            self.model_version = "sw3"
        elif model_id in ("sw3-pro", "sw3-flash"):
            if not sw3_encoder.is_file():
                ensure_models(directory, model_id=model_id)
            encoder_path = sw3_encoder
            decoder_path = sw3_decoder
            self.model_version = "sw3"
        elif model_id == "sw2":
            if not sw2_encoder.is_file():
                ensure_models(directory, model_id="sw2")
            encoder_path = sw2_encoder
            decoder_path = sw2_decoder
            self.model_version = "sw2"
        elif model_id == "sw1":
            if not sw1_encoder.is_file():
                ensure_models(directory, model_id="sw1")
            encoder_path = sw1_encoder
            decoder_path = None
            self.model_version = "sw1"
        else:
            if not sw3_encoder.is_file() and not sw2_encoder.is_file() and not sw1_encoder.is_file():
                ensure_models(directory)
            if sw3_encoder.is_file():
                encoder_path = sw3_encoder
                decoder_path = sw3_decoder if sw3_decoder.is_file() else sw2_decoder
                self.model_version = "sw3"
            elif sw2_encoder.is_file():
                encoder_path = sw2_encoder
                decoder_path = sw2_decoder
                self.model_version = "sw2"
            else:
                encoder_path = sw1_encoder
                decoder_path = None
                self.model_version = "sw1"

        self.model_id = model_id or (
            "sw3-pro" if self.model_version == "sw3" else self.model_version
        )
        self.tokens = json.loads((directory / "tokens.json").read_text(encoding="utf-8"))
        self.adapter = None
        self.directory = directory
        self.threads = threads
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.spin_duration_us", "1000")
        self.session = ort.InferenceSession(
            str(encoder_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        output_names = [o.name for o in self.session.get_outputs()]
        self.has_features = "enc_feat" in output_names
        self.attention: AttentionDecoder | None = (
            AttentionDecoder(self.tokens, decoder_path, threads=threads)
            if (self.has_features and decoder_path is not None and decoder_path.is_file())
            else None
        )

    def _prepare(self, crops: np.ndarray) -> np.ndarray:
        if crops.ndim != 3 or crops.shape[1:] != (SIDE, SIDE) or not 1 <= len(crops) <= MAX_FRAMES:
            raise ValueError("Expected 1 to 500 grayscale mouth crops of size 88 x 88")
        return ((crops.astype(np.float32) / 255.0 - 0.421) / 0.165)[None, None]

    def predict_features(self, crops: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
        """Return (enc_feat [1, T, 768] | None, ctc_log_probs [T, V]) in one encoder pass."""
        video = self._prepare(crops)
        if self.has_features:
            enc_feat, log_probs = self.session.run(["enc_feat", "log_probs"], {"video": video})
            return enc_feat, log_probs
        return None, self.session.run(["log_probs"], {"video": video})[0]

    def predict(self, crops: np.ndarray) -> np.ndarray:
        _, log_probs = self.predict_features(crops)
        return log_probs

    def decode_hybrid_hyps(
        self, enc_feat: np.ndarray, log_probs: np.ndarray, beam_size: int = 4
    ) -> list[Hypothesis]:
        if self.attention is None or enc_feat is None:
            return []
        return self.attention.decode(enc_feat, log_probs, beam_size=beam_size)

    def decode_hybrid(
        self, enc_feat: np.ndarray, log_probs: np.ndarray, beam_size: int = 4
    ) -> list[tuple[str, float]]:
        return [(h.text, h.score) for h in self.decode_hybrid_hyps(enc_feat, log_probs, beam_size=beam_size)]

    def score_sequence(
        self, enc_feat: np.ndarray, log_probs: np.ndarray, token_ids: list[int] | tuple[int, ...]
    ) -> Hypothesis | None:
        if self.attention is None or enc_feat is None or not token_ids:
            return None
        return self.attention.score_sequence(enc_feat, log_probs, token_ids)

    def adapt(self, scores: np.ndarray, crops: np.ndarray) -> np.ndarray:
        if self.adapter is None:
            self.adapter = Adapter(self.tokens)
        return self.adapter(scores, crops)

    def read(self, crops: np.ndarray) -> str:
        enc_feat, log_probs = self.predict_features(crops)
        if self.attention is not None and enc_feat is not None:
            hyps = self.attention.decode(enc_feat, log_probs, beam_size=4)
            if hyps:
                return hyps[0].text
        return greedy(log_probs, self.tokens)

    def words(self, crops: np.ndarray) -> list[Word]:
        return decode(self.predict(crops), self.tokens)
