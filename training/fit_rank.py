"""Learn visual and English weights for minimizing word errors across N-best lists."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from lipreader.ranking import FEATURES

from .choices import TABLES
from .fetch import DATA


def load(folder, split):
    groups = set()
    samples = []
    frames = words = raw = 0
    for file in sorted(folder.glob("*.npz")):
        with np.load(file, allow_pickle=False) as record:
            if str(record["split"]) != split:
                continue
            groups.add(str(record["group"]))
            frames += int(record["frames"])
            words += int(record["words"])
            raw += int(record["greedy"])
            samples.append((record["inputs"], record["edits"]))
    if not samples:
        raise ValueError(f"No examples for {split}")
    print(
        split,
        "clips",
        len(samples),
        "talks",
        len(groups),
        "frames",
        frames,
        "words",
        words,
        "greedy edits",
        raw,
        flush=True,
    )
    return samples, groups


def probabilities(scores):
    offset = scores.max(axis=1, keepdims=True)
    mass = np.exp(scores - offset)
    total = mass.sum(axis=1, keepdims=True)
    return (offset + np.log(total)).ravel(), mass / total


def fit(samples, reg=0.002, softness=2.5):
    # One training item per clip. Penalize a path by the number of word edits
    # above its best attainable decode, avoiding arbitrary tie breaking.
    useful = [(x, e) for x, e in samples if len(e) > 1 and e.max() > e.min()]
    if not useful:
        raise ValueError("No competing paths with different error counts")
    width = max(len(e) for _, e in useful)
    dim = useful[0][0].shape[1]
    x = np.zeros((len(useful), width, dim))
    delta = np.zeros(x.shape[:2])
    mask = np.full(x.shape[:2], -np.inf)
    for i, (rows, edits) in enumerate(useful):
        x[i, : len(edits)] = rows - rows[0]
        delta[i, : len(edits)] = edits - edits.min()
        mask[i, : len(edits)] = 0
    print("Clips with differing errors", len(useful), flush=True)
    initial = np.zeros(dim)
    initial[0] = 1
    if dim > len(FEATURES):
        initial[-1] = 0.25

    def loss(weights):
        scores = np.einsum("ijk,k->ij", x, weights) + mask
        full, p = probabilities(scores)
        reduced, q = probabilities(scores - softness * delta)
        diff = weights - initial
        value = (full - reduced).mean() + reg * (diff @ diff)
        grad = np.einsum("ijk,ij->k", x, p - q) / len(useful) + 2 * reg * diff
        return value, grad

    bounds = [(0.25, 4)] + [(-3, 3)] * (len(initial) - 1)
    if dim > len(FEATURES):
        bounds[-1] = (0.0, 1.0)
    result = minimize(loss, initial, jac=True, bounds=bounds, method="L-BFGS-B")
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(result.message)
    return result.x / result.x[0]


def report(samples, weights):
    costs = np.zeros(3, dtype=int)
    for inputs, edits in samples:
        if len(edits):
            costs += [edits[0], edits[(inputs @ weights).argmax()], edits.min()]
    print("Top CTC / learned / oracle word edits on nonempty paths", costs, flush=True)
    return int(costs[1])


def train(folder: Path, output: Path):
    training, train_groups = load(folder, "train")
    dev, dev_groups = load(folder, "dev")
    if train_groups & dev_groups:
        raise ValueError("The same talk appears in two splits")
    best = None
    for reg in (0.0002, 0.0005, 0.002, 0.01):
        candidate = fit(training, reg=reg)
        dev_edits = report(dev, candidate)
        print(f"shortlist reg={reg} dev edits {dev_edits}", flush=True)
        if best is None or dev_edits < best[0]:
            best = (dev_edits, reg, candidate)
    _, selected, weights = best
    print("Selected shortlist reg", selected, flush=True)
    report(training, weights)
    report(dev, weights)
    model = dict(zip(FEATURES, weights.tolist(), strict=True))
    print(model)
    output.write_text(json.dumps(model, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=TABLES)
    parser.add_argument("--output", type=Path, default=DATA / "rank.json")
    args = parser.parse_args()
    train(args.folder, args.output)
