"""Features for training and serving a visual English hypothesis ranker."""

import json
import math
from pathlib import Path

import numpy as np

from .beam import candidates
from .lattice import expand_lattice
from .terms import Terms
from .vocabulary import Vocabulary

WEIGHTS = Path(__file__).with_name("ranking.json")

FEATURES = (
    "visual",
    "words",
    "letters",
    "phones",
    "missing",
    "unpronounced",
    "unheard",
    "frequency",
    "pair",
    "triple",
    "repeat",
    "fragment",
    "duration",
    "rate",
    "ending",
    "consensus",
)


def features(vocab: Vocabulary, choices: list[tuple[str, float]], frames: int):
    """Keep the visual score and independent word/context evidence for each path."""
    rows = []
    posterior = {}
    total = sum(math.exp(score) for _, score in choices)
    for text, score in choices:
        for word in set(text.split()):
            posterior[word] = posterior.get(word, 0) + math.exp(score) / total
    for text, score in choices:
        words = text.split()
        a = b = 0
        missing = unpronounced = unheard = phones = repeat = fragment = 0
        frequency = pair = triple = consensus = 0.0
        for word in words:
            c = vocab.lookup(word)
            missing += int(not c)
            unpronounced += int(not vocab.phones[c])
            unheard += int(not vocab.count[c])
            phones += vocab.phones[c] or max(1, round(len(word) * 0.83))
            repeat += int(b == c and c != 0)
            fragment += int(len(word) == 1 and word not in ("a", "i"))
            uni, bi, tri = vocab.context(a, b, c)
            frequency += uni + 7
            pair += bi - uni
            triple += tri - bi
            consensus += posterior[word] - 0.5
            a, b = b, c
        # Penalize large departures from typical speaking rates in either direction.
        scale = math.sqrt(frames)
        rows.append(
            (
                score,
                len(words),
                len(text) - len(words) + 1,
                phones,
                missing,
                unpronounced,
                unheard,
                frequency,
                pair,
                triple,
                repeat,
                fragment,
                abs(phones * 2.5 - frames) / scale,
                abs(len(words) * 8.5 - frames) / scale,
                int(not vocab.lookup(words[-1])),
                consensus,
            )
        )
    return np.array(rows, dtype=np.float64).reshape(-1, len(FEATURES))


def alternatives(
    logp,
    tokens,
    width: int = 48,
    *,
    vocab: Vocabulary | None = None,
    lm_weight: float = 0.0,
    lattice: bool = False,
):
    options = candidates(logp, tokens, width=width, vocab=vocab, lm_weight=lm_weight)
    if not options:
        return []
    pruned = [(text, score) for text, score in options if score >= options[0][1] - 6]
    if lattice and len(pruned) >= 2:
        pruned = expand_lattice(pruned)
    return pruned


class Ranker:
    def __init__(self, path=WEIGHTS):
        config = json.loads(path.read_text(encoding="utf-8"))
        self.shortlist = np.array([config["shortlist"][name] for name in FEATURES])
        self.final = np.array([config["final"][name] for name in (*FEATURES, "neural")])
        meta = config.get("decoder", {})
        self.beam_lm_draft = float(meta.get("beam_lm_draft", 0.0))
        self.beam_lm_final = float(meta.get("beam_lm_final", 0.0))
        self.use_lattice = bool(meta.get("lattice", False))
        self.finalists = int(meta.get("finalists", 8))
        self.word_bonus = float(meta.get("word_bonus", 4.0))
        self.vocab = Vocabulary()
        self.terms = Terms()

    def choose(self, choices, frames, scorer=None):
        if not choices:
            return ""
        if len(choices) == 1:
            return choices[0][0]
        rows = features(self.vocab, choices, frames)
        bonuses = np.array([self.terms.bonus(t) for t, _ in choices])
        priority = rows @ self.shortlist + bonuses
        ids = np.argsort(-priority, kind="stable")[: self.finalists]
        ids = ids[priority[ids] >= priority.max() - 5]
        texts = [choices[i][0] for i in ids]
        if scorer is None or len(texts) == 1 or max(map(len, texts)) > 160:
            return texts[0]
        language = scorer(texts) + self.word_bonus * rows[ids, 1]
        combined = rows[ids] @ self.final[:-1] + self.final[-1] * language + bonuses[ids]
        return texts[int(combined.argmax())]

    def read(self, logp, tokens, scorer=None):
        is_final = scorer is not None
        choices = alternatives(
            logp,
            tokens,
            width=48 if is_final else 16,
            vocab=self.vocab,
            lm_weight=self.beam_lm_final if is_final else self.beam_lm_draft,
            lattice=is_final and self.use_lattice,
        )
        return self.choose(choices, len(logp), scorer)
