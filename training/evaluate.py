"""Compare visual and final English decodes on disjoint evaluation windows."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from lipreader.adaptation import WEIGHTS, Adapter
from lipreader.assets import MODELS
from lipreader.beam import candidates
from lipreader.english import errors, normalize
from lipreader.language import English
from lipreader.model import greedy

from .cache import restore


def compare(folder, path, split, *, rank=True):
    tokens = json.loads((MODELS / "tokens.json").read_text(encoding="utf-8"))
    net = Adapter(tokens, path)
    lm = English() if rank else None
    counts = Counter()
    for sample in sorted(folder.glob("*.npz")):
        with np.load(sample, allow_pickle=False) as data:
            subset = str(data["split"])
            if (
                subset == "train"
                and str(data["group"]).startswith("whisper/")
                and int(sample.stem[:8], 16) % 6 == 0
            ):
                subset = "whisper_dev"
            if subset != split:
                continue
            target = normalize(str(data["label"]))
            baseline = restore(data, len(tokens))
            ids = data["indices"]
            scores = net.adjust(ids, data["scores"], data["blank"], data["mean"], data["contrast"])
            adjusted = baseline.copy()
            adjusted[:, 0] = scores[:, 0]
            np.put_along_axis(adjusted, ids, scores[:, 1:], axis=1)
            adjusted -= np.log(np.exp(adjusted).sum(axis=1, keepdims=True))
            counts["clips"] += 1
            counts["words"] += len(target)
            for name, logits in [("base", baseline), ("adapter", adjusted)]:
                raw = greedy(logits, tokens)
                counts[name] += errors(target, normalize(raw))
                if lm:
                    text = (
                        (lm.choose(candidates(logits, tokens), whisper=name == "adapter") or raw)
                        if raw
                        else ""
                    )
                    counts[name + "_ranked"] += errors(target, normalize(text))
    if not counts["words"]:
        raise ValueError(f"No data in {split} split")
    print(split, dict(counts))
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(".local/ctc"))
    parser.add_argument("--adapter", type=Path, default=WEIGHTS)
    parser.add_argument("--split", choices=["dev", "whisper_dev", "test"], default="dev")
    parser.add_argument("--greedy", action="store_true")
    args = parser.parse_args()
    compare(args.folder, args.adapter, args.split, rank=not args.greedy)
