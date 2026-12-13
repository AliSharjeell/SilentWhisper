"""Choose language fusion parameters on speaker-grouped validation clips only."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from lipreader.language import English
from lipreader.ranking import FEATURES

from .choices import TABLES
from .fetch import DATA

SETTINGS = list(product((0.0, 0.4, 0.7, 1.0, 1.3), (0, 0.1, 0.18, 0.25, 0.35, 0.5), (2, 4, 6, 8)))


def run(folder: Path, weights: Path, cache: Path):
    params = json.loads(weights.read_text())
    theta = np.array([params[name] for name in FEATURES])
    english = English(threads=3)
    cache.mkdir(exist_ok=True, parents=True)
    totals = Counter()
    grid = np.asarray(SETTINGS)
    costs = np.zeros(len(grid), dtype=np.int64)
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            if str(data["split"]) != "dev":
                continue
            x = data["inputs"]
            errors = data["edits"]
            texts = data["texts"].tolist()
            totals["clips"] += 1
            totals["words"] += int(data["words"])
            raw = int(data["greedy"])
            totals["greedy"] += raw
        if not texts:
            costs += raw
            totals["lexical"] += raw
            continue
        learned = x @ theta
        totals["lexical"] += int(errors[learned.argmax()])
        priority = np.argsort(-learned, kind="stable")[:8]
        priority = priority[learned[priority] >= learned.max() - 5]
        selected = [texts[i] for i in priority]
        stored = cache / (path.stem + ".json")
        scores = json.loads(stored.read_text()) if stored.is_file() else {}
        missing = [t for t in selected if t not in scores]
        if len(selected) == 1 or max(map(len, selected)) > 160:
            language = np.zeros(len(selected))
        else:
            if missing:
                scores.update(zip(missing, english.scores(missing).tolist(), strict=True))
                stored.write_text(json.dumps(scores), encoding="utf-8")
            language = np.array([scores[t] for t in selected])
        visual, lengths = x[priority, 0], x[priority, 1]
        blend = visual + grid[:, :1] * (learned[priority] - visual)
        joint = blend + grid[:, 1:2] * (language + grid[:, 2:] * lengths)
        costs += errors[priority][joint.argmax(axis=1)]
        if totals["clips"] % 100 == 0:
            print(totals["clips"], "validation clips", flush=True)
    print(dict(totals))
    for i in np.argsort(costs)[:10]:
        print(SETTINGS[i], costs[i])
    for value in (0, 0.4, 0.7, 1):
        for weight in (0.18, 0.25):
            print(
                value,
                weight,
                [int(costs[SETTINGS.index((value, weight, b))]) for b in (2, 4, 6, 8)],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DATA / "rank.json")
    args = parser.parse_args()
    run(TABLES, args.weights, DATA / "dev-english")
