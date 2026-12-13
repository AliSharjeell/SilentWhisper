"""Features for training and serving a visual English hypothesis ranker."""

import math

import numpy as np

from .beam import candidates
from .vocabulary import Vocabulary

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


def alternatives(logp, tokens, width=48):
    options = candidates(logp, tokens, width=width)
    if not options:
        return []
    return [(text, score) for text, score in options if score >= options[0][1] - 6]
