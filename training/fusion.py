"""Collect a reproducible subset of spoken clips for fitting neural language fusion."""

import argparse
import json
from pathlib import Path

import numpy as np

from lipreader.language import English
from lipreader.ranking import FEATURES

from .choices import TABLES
from .fetch import DATA

SEED = Path(__file__).with_name("seed-shortlist.json")


def collect(
    folder: Path,
    weights: Path,
    out: Path,
    split: str,
    *,
    finalists: int = 12,
    stride: int = 4,
):
    params = json.loads(weights.read_text())
    theta = np.array([params[name] for name in FEATURES])
    english = English(threads=4)
    out.mkdir(exist_ok=True, parents=True)
    saved = 0
    for source in sorted(folder.glob("*.npz")):
        if split == "train" and int(source.stem[:8], 16) % stride:
            continue
        dest = out / source.name
        if dest.exists():
            continue
        with np.load(source, allow_pickle=False) as data:
            if str(data["split"]) != split:
                continue
            inputs = data["inputs"]
            if len(inputs) == 0:
                continue
            scores = inputs @ theta
            ids = np.argsort(-scores, kind="stable")[:finalists]
            ids = ids[scores[ids] >= scores.max() - 5]
            rows = inputs[ids]
            words = int(data["words"])
            edits = data["edits"][ids]
            texts = data["texts"][ids].tolist()
            group = str(data["group"])
        if split == "train" and edits.max() == edits.min():
            continue
        if len(texts) > 1 and max(map(len, texts)) <= 160:
            neural = english.scores(texts)
        else:
            neural = np.zeros(len(texts))
        temp = dest.with_suffix(".part")
        with temp.open("wb") as f:
            np.savez(
                f,
                inputs=np.column_stack([rows, neural + 4 * rows[:, 1]]),
                edits=edits,
                split=split,
                words=words,
                group=group,
            )
        temp.replace(dest)
        saved += 1
        if saved % 100 == 0:
            print(saved, split, "examples", flush=True)
    print("New fusion examples", saved, split, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=TABLES)
    parser.add_argument("--weights", type=Path, default=SEED)
    parser.add_argument("--split", choices=("train", "dev"), default="train")
    parser.add_argument("--out", type=Path, default=DATA / "fusion")
    parser.add_argument("--finalists", type=int, default=12)
    parser.add_argument("--stride", type=int, default=4)
    args = parser.parse_args()
    collect(
        args.folder,
        args.weights,
        args.out,
        args.split,
        finalists=args.finalists,
        stride=args.stride,
    )
