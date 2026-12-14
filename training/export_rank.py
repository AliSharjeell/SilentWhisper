"""Combine the word ranker and language weights into one small desktop model."""

import argparse
import json
import math
from pathlib import Path

from lipreader.ranking import FEATURES

from .fetch import DATA


def combine(
    shortlist,
    final,
    output,
    *,
    beam_lm_draft: float = 0.08,
    beam_lm_final: float = 0.12,
    lattice: bool = True,
    finalists: int = 12,
):
    model = {}
    for key, path, expected in [
        ("shortlist", shortlist, FEATURES),
        ("final", final, (*FEATURES, "neural")),
    ]:
        params = json.loads(path.read_text(encoding="utf-8"))
        if set(params) != set(expected) or not all(map(math.isfinite, params.values())):
            raise ValueError(f"Invalid {key} coefficients")
        model[key] = params
    model["decoder"] = {
        "beam_lm_draft": beam_lm_draft,
        "beam_lm_final": beam_lm_final,
        "lattice": lattice,
        "finalists": finalists,
        "word_bonus": 4.0,
    }
    temporary = output.with_suffix(".part")
    temporary.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shortlist", type=Path, default=DATA / "rank.json")
    parser.add_argument("--final", type=Path, default=DATA / "fusion.json")
    parser.add_argument("--output", type=Path, default=DATA / "candidate-rank.json")
    parser.add_argument("--beam-lm-draft", type=float, default=0.08)
    parser.add_argument("--beam-lm-final", type=float, default=0.12)
    parser.add_argument("--no-lattice", action="store_true")
    parser.add_argument("--finalists", type=int, default=12)
    args = parser.parse_args()
    combine(
        args.shortlist,
        args.final,
        args.output,
        beam_lm_draft=args.beam_lm_draft,
        beam_lm_final=args.beam_lm_final,
        lattice=not args.no_lattice,
        finalists=args.finalists,
    )
