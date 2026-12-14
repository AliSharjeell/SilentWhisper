"""Compare text-only and learned language fusion on unseen development talks."""

import argparse
import json
from pathlib import Path

import numpy as np

from lipreader.ranking import FEATURES

from .fetch import DATA
from .fit_rank import fit


def examples(folder: Path):
    train, dev = [], []
    groups = {"train": set(), "dev": set()}
    for source in sorted(folder.glob("*.npz")):
        with np.load(source, allow_pickle=False) as data:
            split = str(data["split"])
            groups[split].add(str(data["group"]))
            sample = data["inputs"], data["edits"]
            (train if split == "train" else dev).append(sample)
    if groups["train"] & groups["dev"]:
        raise ValueError("Talk overlaps training and validation")
    return train, dev


def cost(rows, weights):
    return sum(int(edits[(x @ weights).argmax()]) for x, edits in rows)


def run(folder: Path, output: Path):
    train, dev = examples(folder)
    if not train or not dev:
        raise ValueError("Collect both train and dev fusion scores first")
    print("Fusion training examples", len(train), "validation", len(dev))
    names = (*FEATURES, "neural")
    models = {}
    for reg in (0.002, 0.01, 0.05, 0.1, 0.2, 0.5):
        params = fit(train, reg=reg)
        models[f"learned-{reg}"] = params
    for coefficient in (0.18, 0.22, 0.25, 0.30, 0.35, 0.5):
        for bonus in (2.0, 2.5, 3.0, 4.0, 6.0, 8.0):
            params = np.zeros(len(names))
            params[0] = 1
            params[1] = (bonus - 4) * coefficient
            params[-1] = coefficient
            models[f"context-{coefficient}-{bonus}"] = params
    for name, w in models.items():
        print(name, cost(dev, w))
    selected = min(models, key=lambda key: cost(dev, models[key]))
    print("Selected", selected)
    model = dict(zip(names, models[selected].tolist(), strict=True))
    output.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DATA / "fusion")
    parser.add_argument("--output", type=Path, default=DATA / "fusion.json")
    args = parser.parse_args()
    run(args.folder, args.output)
