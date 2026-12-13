"""Export only learned numeric parameters for the lightweight desktop runtime."""

import argparse
import json
from pathlib import Path

import numpy as np

from lipreader.adaptation import WEIGHTS


def export(checkpoint: Path, output: Path, scale: float):
    with np.load(checkpoint, allow_pickle=False) as model:
        values = {name: model[name].tolist() for name in ("w1", "b1", "w2", "b2")}
    values["scale"] = scale
    output.write_text(json.dumps(values, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=WEIGHTS)
    parser.add_argument("--scale", type=float, default=0.5)
    args = parser.parse_args()
    export(args.checkpoint, args.output, args.scale)
