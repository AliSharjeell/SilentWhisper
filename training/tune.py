"""Select whisper-only decoder settings using validation phrases, never test labels."""

import json
from pathlib import Path

import numpy as np

from lipreader.adaptation import Adapter
from lipreader.assets import MODELS
from lipreader.beam import candidates
from lipreader.english import errors, normalize
from lipreader.language import English
from lipreader.model import greedy

from .cache import restore


def main():
    tokens = json.loads((MODELS / "tokens.json").read_text(encoding="utf-8"))
    lm = English()
    net = Adapter(tokens, Path(".local/epochs/best.npz"))
    scales = [0, 0.25, 0.5, 1.0]
    language = [0.0, 0.12, 0.25, 0.4, 0.6]
    bonuses = [2, 4, 6, 8]
    edits = np.zeros((len(scales), len(language), len(bonuses)), int)
    for path in sorted(Path(".local/ctc").glob("*.npz")):
        if int(path.stem[:8], 16) % 6:
            continue
        with np.load(path) as item:
            if str(item["split"]) != "train" or not str(item["group"]).startswith("whisper/"):
                continue
            target = normalize(str(item["label"]))
            base = restore(item, len(tokens))
            for i, scale in enumerate(scales):
                net.scale = scale
                p = base.copy()
                ids = item["indices"]
                adj = net.adjust(ids, item["scores"], item["blank"], item["mean"], item["contrast"])
                p[:, 0] = adj[:, 0]
                np.put_along_axis(p, ids, adj[:, 1:], axis=1)
                p -= np.log(np.exp(p).sum(axis=1, keepdims=True))
                opts = candidates(p, tokens)
                if not opts or not greedy(p, tokens):
                    edits[i] += len(target)
                    continue
                choices = [(t, s) for t, s in opts[:8] if s >= opts[0][1] - 4]
                texts = [t for t, _ in choices]
                scores = lm.scores(texts)
                for j, w in enumerate(language):
                    for k, b in enumerate(bonuses):
                        joint = [
                            s + w * (l + b * len(t.split())) for (t, s), l in zip(choices, scores)
                        ]
                        edits[i, j, k] += errors(target, normalize(texts[int(np.argmax(joint))]))
    for strength, table in zip(scales, edits):
        print("Strength", strength, "rows", language, "columns", bonuses)
        print(table)


if __name__ == "__main__":
    main()
