"""Bounded CTC prefix search with optional in-beam spoken-English language fusion."""

import math
from collections import defaultdict

import numpy as np


def _word_lm_step(vocab, a: int, b: int, word: str) -> tuple[int, int, float]:
    """Incremental trigram log-probability step for one completed word."""
    c = vocab.lookup(word)
    if not c:
        return b, 0, -14.5
    _, _, tri = vocab.context(a, b, c)
    # Center around typical spoken word log-prob so length bias stays small
    return b, c, tri + 7.5


def candidates(
    log_probs: np.ndarray,
    tokens: list[str],
    width: int = 12,
    *,
    vocab=None,
    lm_weight: float = 0.0,
):
    """Run CTC prefix beam search.

    When `vocab` and `lm_weight > 0` are supplied, word-boundary n-gram scores
    guide beam pruning so valid English, coding, and gaming words are not pruned
    early. Returned scores remain pure visual log-probabilities so downstream
    rankers combine visual and language evidence cleanly without double-counting.
    """
    use_lm = vocab is not None and lm_weight > 0.0
    # Cache per-prefix incremental LM state: prefix -> (prev_id, curr_id, lm_logp, partial_word)
    lm_state: dict[tuple[int, ...], tuple[int, int, float, str]] = {(): (0, 0, 0.0, "")}

    def get_lm(prefix: tuple[int, ...]) -> tuple[int, int, float, str]:
        state = lm_state.get(prefix)
        if state is not None:
            return state
        parent = prefix[:-1]
        a, b, score, buf = get_lm(parent)
        piece = tokens[prefix[-1]]
        if piece.startswith("▁"):
            if buf:
                a, b, step = _word_lm_step(vocab, a, b, buf)
                score += step
            buf = piece[1:].lower()
        else:
            buf = buf + piece.lower()
        state = (a, b, score, buf)
        lm_state[prefix] = state
        return state

    def rank_key(prefix: tuple[int, ...], mass: list[float]) -> float:
        vis = math.log(max(mass[0] + mass[1], 1e-30))
        if not use_lm:
            return vis
        _, _, score, _ = get_lm(prefix)
        return vis + lm_weight * score

    # Each prefix has separate probability mass for paths ending in a blank
    # and a non-blank. This lets e.g. repeated letters survive a blank.
    beam = {(): [1.0, 0.0]}
    for row in log_probs:
        p_blank = math.exp(float(row[0]))
        options = np.flatnonzero(row > -5.5)
        pieces = [
            (int(i), math.exp(float(row[i])))
            for i in sorted(options, key=row.__getitem__, reverse=True)[:8]
            if 1 < i < len(tokens) - 1
        ]
        if not pieces and p_blank > 0.99:
            beam = {prefix: [sum(mass), 0.0] for prefix, mass in beam.items()}
            continue
        paths = defaultdict(lambda: [0.0, 0.0])
        for prefix, (blank, emitting) in beam.items():
            total = blank + emitting
            paths[prefix][0] += total * p_blank
            for token, probability in pieces:
                if prefix and prefix[-1] == token:
                    paths[prefix][1] += emitting * probability
                    paths[prefix + (token,)][1] += blank * probability
                else:
                    paths[prefix + (token,)][1] += total * probability
        if use_lm:
            best = sorted(paths, key=lambda key: rank_key(key, paths[key]), reverse=True)[:width]
        else:
            best = sorted(paths, key=lambda key: sum(paths[key]), reverse=True)[:width]
        # Rescale visual mass without changing relative visual odds of surviving paths.
        norm = max(max(sum(paths[k]) for k in best), 1e-30)
        beam = {key: [value / norm for value in paths[key]] for key in best}

    combined = defaultdict(float)
    for prefix, mass in beam.items():
        text = "".join(tokens[i] for i in prefix).replace("▁", " ").strip().lower()
        if text and sum(mass) > 1e-6:
            combined[text] += sum(mass)
    if not combined:
        return []
    top_mass = max(combined.values())
    return sorted(
        [(text, math.log(mass / top_mass)) for text, mass in combined.items()],
        key=lambda item: item[1],
        reverse=True,
    )
