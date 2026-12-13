"""Small video-conditioned CTC adapter. Inference uses only NumPy."""

import json
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).with_name("whisper.json")
WIDTH = 48
INPUTS = 22
OUTPUTS = 5


def token_features(tokens: list[str]):
    """Shared parameters for word starts, suffixes and short pieces."""
    return np.array(
        [
            [token.startswith("▁"), len(token.lstrip("▁")) <= 1, min(len(token), 8) / 8]
            for token in tokens
        ],
        dtype=np.float32,
    )


def sparse(log_probs: np.ndarray):
    top = np.argpartition(log_probs[:, 1:], -WIDTH, axis=1)[:, -WIDTH:] + 1
    return top, np.take_along_axis(log_probs, top, axis=1)


def prepare(ids, scores, blank, brightness, contrast, table):
    """Build per-frame MLP inputs and the logit correction basis shared with training."""
    order = np.argsort(-scores, axis=1)
    top = np.take_along_axis(scores, order[:, :3], axis=1)
    first = np.take_along_axis(ids, order[:, :1], axis=1)[:, 0]
    nonblank = np.clip(1 - np.exp(blank), 0, 1)
    conditional = np.exp(scores - top[:, :1])
    conditional /= conditional.sum(axis=1, keepdims=True)
    entropy = -(conditional * np.log(np.maximum(conditional, 1e-8))).sum(axis=1)
    around = np.pad(nonblank, 3)
    distance = np.minimum(np.arange(len(ids)), np.arange(len(ids))[::-1])
    features = np.column_stack(
        [
            nonblank,
            np.maximum(blank, -10) / 10,
            np.exp(top),
            np.clip(top[:, 0] - top[:, 1], 0, 6) / 6,
            entropy / 4,
            table[first],
            (brightness - 110) / 80,
            (contrast - 36) / 36,
            np.minimum(distance / 12, 1),
            *[around[i : i + len(ids)] for i in (0, 1, 2, 4, 5, 6)],
            nonblank.mean() * np.ones(len(ids)),
            (entropy / 4).mean() * np.ones(len(ids)),
            np.clip((top[:, 0] - blank) / 6, -1, 1),
        ]
    ).astype(np.float32)
    # Blank is category zero. A residual scales the nonblank margin and
    # three token-shape features. Never synthesize a missing candidate.
    basis = np.zeros((len(ids), ids.shape[1] + 1, OUTPUTS), dtype=np.float32)
    basis[:, 0, 0] = 1
    basis[:, 1:, 1] = np.maximum(scores - top[:, :1], -7) / 3
    basis[:, 1:, 2:] = table[ids]
    logits = np.column_stack([blank, scores])
    return features, basis, logits


class Adapter:
    def __init__(self, tokens: list[str], path: Path = WEIGHTS):
        self.table = token_features(tokens)
        if path.suffix == ".json":
            content = json.loads(path.read_text(encoding="utf-8"))
            data = {k: np.asarray(v, dtype=np.float32) for k, v in content.items()}
        else:
            with np.load(path, allow_pickle=False) as arrays:
                data = dict(arrays)
        self.w1, self.b1 = data["w1"], data["b1"]
        self.w2, self.b2 = data["w2"], data["b2"]
        self.scale = float(data["scale"])
        if self.w1.shape != (INPUTS, len(self.b1)) or self.w2.shape != (len(self.b1), OUTPUTS):
            raise ValueError("Incompatible CTC adapter")

    def adjust(self, ids, scores, blank, brightness, contrast):
        x, basis, logits = prepare(ids, scores, blank, brightness, contrast, self.table)
        hidden = np.tanh(x @ self.w1 + self.b1)
        delta = np.tanh(hidden @ self.w2 + self.b2) * self.scale
        return logits + np.einsum("tij,tj->ti", basis, delta)

    def __call__(self, log_probs, crops):
        ids, scores = sparse(log_probs)
        adjusted = self.adjust(
            ids, scores, log_probs[:, 0], crops.mean(axis=(1, 2)), crops.std(axis=(1, 2))
        )
        result = log_probs.copy()
        result[:, 0] = adjusted[:, 0]
        np.put_along_axis(result, ids, adjusted[:, 1:], axis=1)
        return result - np.log(np.exp(result).sum(axis=1, keepdims=True))
