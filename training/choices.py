"""Build one supervised example per video from its visual N-best hypotheses."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from lipreader.assets import MODELS
from lipreader.english import errors, normalize
from lipreader.model import greedy
from lipreader.ranking import alternatives, features
from lipreader.vocabulary import Vocabulary

from .cache import restore
from .fetch import DATA

TABLES = DATA / "choices"


def make(folder: Path, output: Path, *, lm_weight: float = 0.0, lattice: bool = False):
    output.mkdir(exist_ok=True, parents=True)
    tokens = json.loads((MODELS / "tokens.json").read_text(encoding="utf-8"))
    vocab = Vocabulary()
    sizes = Counter()
    for source in sorted(folder.glob("*.npz")):
        dest = output / source.name
        if dest.exists():
            continue
        with np.load(source, allow_pickle=False) as data:
            group = str(data["group"])
            split = str(data["split"])
            if split not in ("train", "dev") or group.startswith("whisper/") or group == "heard":
                continue
            reference = normalize(str(data["label"]))
            logp = restore(data, len(tokens))
        options = alternatives(
            logp,
            tokens,
            vocab=vocab if lm_weight > 0 else None,
            lm_weight=lm_weight,
            lattice=lattice,
        )
        inputs = features(vocab, options, len(logp))
        costs = [errors(reference, normalize(t)) for t, _ in options]
        temp = dest.with_suffix(".part")
        with temp.open("wb") as file:
            np.savez(
                file,
                group=group,
                split=split,
                frames=len(logp),
                words=len(reference),
                inputs=inputs.astype(np.float32),
                edits=np.array(costs, dtype=np.int16),
                greedy=errors(reference, normalize(greedy(logp, tokens))),
                texts=np.array([t for t, _ in options]),
            )
        temp.replace(dest)
        sizes[split] += 1
        if sizes.total() % 250 == 0:
            print(dict(sizes), flush=True)
    print("New examples", dict(sizes), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DATA / "ctc")
    parser.add_argument("--output", type=Path, default=TABLES)
    parser.add_argument("--lm-weight", type=float, default=0.12)
    parser.add_argument("--lattice", action="store_true")
    args = parser.parse_args()
    make(args.folder, args.output, lm_weight=args.lm_weight, lattice=args.lattice)
