"""Segment externally captioned whisper recordings without reading a soundtrack."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from lipreader.model import FPS, Reader

from .cache import encode
from .data import Clip


def phrases(records):
    words = []
    for row in records:
        if row["logprob"] < -0.85 or row["compression"] > 2.4 or row["no_speech"] > 0.8:
            if words:
                yield words
                words = []
            continue
        for word in row["words"]:
            start, end, _, text = word
            if words and (start - words[-1][1] > 0.7 or end - words[0][0] > 5.4):
                yield words
                words = []
            words.append(word)
            if text.endswith((".", "?", "!")) and len(words) >= 3:
                yield words
                words = []
    if words:
        yield words


def segments(path: Path):
    """Reserve the final 20% of time with a buffer against adjacent training frames."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    flags = np.load(path.with_suffix(".periodic.npy"), allow_pickle=False)
    boundary = len(flags) * 0.02 * 0.8
    previous = 0
    for words in phrases(rows):
        start, end = words[0][0], words[-1][1]
        if len(words) < 3 or not 0.85 <= end - start <= 5.5:
            continue
        if np.mean([w[2] for w in words]) < 0.74 or len(words) / (end - start) > 5.8:
            continue
        periodic = flags[round(start * 50) : round(end * 50)]
        if not periodic.size or periodic.mean() > 0.27:
            continue
        a, b = max(start - 0.12, previous), end + 0.12
        if b < boundary - 1:
            split = "train"
        elif a > boundary + 1:
            split = "test"
        else:
            continue
        previous = b
        yield a, b, split, " ".join(w[3].strip() for w in words)


def clips(path: Path):
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        images, ratios, offset = data["images"], data["ratios"], float(data["offset"])
    for a, b, split, label in segments(path):
        start = max(0, round((a - offset) * FPS))
        stop = round((b - offset) * FPS)
        crop = images[start:stop]
        shape = ratios[start:stop]
        if not len(crop) or not np.isfinite(shape).all():
            continue
        if np.ptp(shape[:, 0]) < 0.025 or np.median(crop.std(axis=(1, 2))) < 8:
            continue
        key = f"whisper/{path.stem}/{start}-{stop}"
        yield Clip(key, f"whisper/{path.stem}/{split}", crop, label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captions", type=Path, nargs="+")
    parser.add_argument("--folder", type=Path, default=Path(".local/ctc"))
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    reader = Reader()
    for path in args.captions:
        counts = Counter()
        for clip in clips(path):
            encode(clip, reader, args.folder)
            counts[clip.split] += 1
            if counts.total() % 20 == 0:
                print(path.stem, dict(counts), flush=True)
        print(path.stem, "complete", dict(counts), flush=True)


if __name__ == "__main__":
    main()
