"""Score a small batch of visual alternatives, without generating new text."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .assets import MODELS, ensure_models
from .english import sentence
from .ranking import WEIGHTS, Ranker
from .terms import Terms


class English:
    def __init__(self, directory: Path = MODELS, threads: int = 4):
        ensure_models(directory, english=True)
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.ranker = Ranker() if WEIGHTS.is_file() else None
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(directory / "decoder_model_quantized.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def set_terms(self, terms: Terms):
        if self.ranker:
            self.ranker.terms = terms

    def scores(self, texts: list[str]) -> np.ndarray:
        # Include a fixed start token and a common sentence boundary.
        rows = [[50256] + self.tokenizer.encode(sentence(t) + ".").ids for t in texts]
        ids = np.zeros((len(rows), max(map(len, rows))), dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, row in enumerate(rows):
            ids[i, : len(row)] = row
            mask[i, : len(row)] = 1
        logits = self.session.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
        logits -= logits.max(axis=2, keepdims=True)
        chosen = np.take_along_axis(logits[:, :-1], ids[:, 1:, None], axis=2).squeeze(-1)
        normalizer = np.log(np.exp(logits[:, :-1], out=logits[:, :-1]).sum(axis=2))
        return ((chosen - normalizer) * mask[:, 1:]).sum(axis=1)

    def choose(self, options: list[tuple[str, float]], *, whisper=False) -> str:
        if not options:
            return ""
        choices = [(t, s) for t, s in options[:8] if s >= options[0][1] - 4.0]
        if len(choices) == 1 or max(len(text) for text, _ in choices) > 160:
            return choices[0][0]
        scores = self.scores([t for t, _ in choices])
        # A word bonus counters a language model's bias toward shorter strings.
        bonus = 8 if whisper else 4
        joint = [
            visual + 0.25 * (score + bonus * len(text.split()))
            for (text, visual), score in zip(choices, scores)
        ]
        return choices[int(np.argmax(joint))][0]
