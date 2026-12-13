"""Bounded CTC prefix search. Only the visual model can propose a word."""

import math
from collections import defaultdict

import numpy as np


def candidates(log_probs: np.ndarray, tokens: list[str], width: int = 12):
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
        best = sorted(paths, key=lambda key: sum(paths[key]), reverse=True)[:width]
        # Rescale without changing the relative odds of surviving paths.
        norm = max(sum(paths[best[0]]), 1e-30)
        beam = {key: [value / norm for value in paths[key]] for key in best}

    combined = defaultdict(float)
    for prefix, mass in beam.items():
        text = "".join(tokens[i] for i in prefix).replace("▁", " ").strip().lower()
        if text and sum(mass) > 1e-6:
            combined[text] += sum(mass)
    return sorted(
        [(text, math.log(mass)) for text, mass in combined.items()],
        key=lambda item: item[1],
        reverse=True,
    )
