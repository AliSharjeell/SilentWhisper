"""Paired evaluation against the prior decoder using the same stored video posteriors."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from lipreader.assets import MODELS
from lipreader.beam import candidates
from lipreader.english import errors, normalize
from lipreader.language import English
from lipreader.model import greedy
from lipreader.ranking import WEIGHTS, Ranker

from .cache import restore
from .fetch import DATA


def examples(split):
    folder = DATA / ("benchmark" if split == "test" else "ctc")
    for source in sorted(folder.glob("*.npz")):
        with np.load(source, allow_pickle=False) as data:
            if str(data["split"]) != split:
                continue
            if (str(data["group"]) == "benchmark") != (split == "test"):
                raise ValueError("Unexpected benchmark source")
            yield source, data


def measure(weights: Path, split: str, *, prior_weights: Path | None = None):
    tokens = json.loads((MODELS / "tokens.json").read_text(encoding="utf-8"))
    legacy = English(legacy=True)
    english = English()
    prior_ranker = Ranker(prior_weights) if prior_weights else None
    ranker = Ranker(weights)
    results = []
    times = []
    for i, (source, data) in enumerate(examples(split), 1):
        logp = restore(data, len(tokens))
        raw = greedy(logp, tokens)
        start = perf_counter()
        if prior_ranker:
            previous = (prior_ranker.read(logp, tokens, legacy.scores) or raw) if raw else ""
        else:
            previous = (legacy.choose(candidates(logp, tokens)) or raw) if raw else ""
        middle = perf_counter()
        draft = (ranker.read(logp, tokens) or raw) if raw else ""
        final_start = perf_counter()
        final = (ranker.read(logp, tokens, english.scores) or raw) if raw else ""
        end = perf_counter()
        times.append((middle - start, final_start - middle, end - final_start))
        # Reference stays out of both decoding passes.
        expected = normalize(str(data["label"]))
        row = [
            len(expected),
            *(errors(expected, normalize(s)) for s in (raw, draft, previous, final)),
        ]
        results.append(row)
        if i % 100 == 0:
            print(i, "clips evaluated", flush=True)
    if not results:
        raise ValueError("No matching evaluation examples")
    rows = np.asarray(results)
    words = rows[:, 0].sum()
    print("Clips", len(rows), "reference words", words)
    for col, name in enumerate(["old draft", "new draft", "old final", "new final"], 1):
        edits = rows[:, col].sum()
        print(
            name,
            "edits",
            edits,
            "WER",
            round(100 * edits / words, 3),
            "exact",
            int((rows[:, col] == 0).sum()),
        )
    print(
        "Median ms old final / new draft / new final", np.round(np.median(times, axis=0) * 1000, 2)
    )
    rng = np.random.default_rng(14)
    for col in (1, 3):
        change = rows[:, col + 1] - rows[:, col]
        sampled = rng.integers(0, len(rows), size=(2000, len(rows)))
        differences = change[sampled].sum(axis=1) / rows[sampled, 0].sum(axis=1)
        print(
            "draft" if col == 1 else "final",
            "better",
            (change < 0).sum(),
            "worse",
            (change > 0).sum(),
            "95% clip bootstrap delta (pp)",
            np.round(100 * np.quantile(differences, [0.025, 0.975]), 2),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--prior-weights", type=Path, default=None)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()
    measure(args.weights, args.split, prior_weights=args.prior_weights)
