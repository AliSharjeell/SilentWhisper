"""Combine the word ranker and language weights into one small desktop model."""

import argparse
import json
import math
from pathlib import Path

from lipreader.ranking import FEATURES

from .fetch import DATA


def combine(shortlist, final, output):
    model = {}
    for key, path, expected in [
        ("shortlist", shortlist, FEATURES),
        ("final", final, (*FEATURES, "neural")),
    ]:
        params = json.loads(path.read_text(encoding="utf-8"))
        if set(params) != set(expected) or not all(map(math.isfinite, params.values())):
            raise ValueError(f"Invalid {key} coefficients")
        model[key] = params
    temporary = output.with_suffix(".part")
    temporary.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shortlist", type=Path, default=DATA / "rank.json")
    parser.add_argument("--final", type=Path, default=DATA / "fusion.json")
    parser.add_argument("--output", type=Path, default=DATA / "candidate-rank.json")
    args = parser.parse_args()
    combine(args.shortlist, args.final, args.output)
