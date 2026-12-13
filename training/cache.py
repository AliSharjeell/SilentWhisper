"""Cache compact visual CTC posteriors to fit adapters without rerunning the encoder."""

import argparse
import hashlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from lipreader.model import Reader

from .data import Clip, silent, talks

KEEP = 48


def encode(clip: Clip, reader: Reader, folder: Path):
    name = hashlib.sha256(clip.key.encode()).hexdigest()
    path = folder / f"{name}.npz"
    if path.is_file():
        return
    logp = reader.predict(clip.frames)
    top = np.argpartition(logp[:, 1:], -KEEP, axis=1)[:, -KEEP:] + 1
    scores = np.take_along_axis(logp, top, axis=1)
    temp = path.with_suffix(".part")
    with temp.open("wb") as out:
        np.savez(
            out,
            group=clip.group,
            label=clip.label,
            split=clip.split,
            indices=top.astype(np.uint16),
            scores=scores,
            blank=logp[:, 0],
            mean=clip.frames.mean(axis=(1, 2)).astype(np.float32),
            contrast=clip.frames.std(axis=(1, 2)).astype(np.float32),
        )
    temp.replace(path)


def restore(item, size: int):
    ids = item["indices"]
    result = np.full((len(ids), size), -100.0, dtype=np.float32)
    result[:, 0] = item["blank"]
    np.put_along_axis(result, ids, item["scores"], axis=1)
    return result


def build(source, reader, folder, streams=1):
    """Bound pending crops. Concurrent streams share the same ONNX weight buffers."""
    clips = silent(source) if source.is_dir() else talks(source)
    start = perf_counter()
    pending = deque()
    with ThreadPoolExecutor(max_workers=streams) as pool:
        for i, clip in enumerate(clips, start=1):
            pending.append(pool.submit(encode, clip, reader, folder))
            if len(pending) >= streams + 1:
                pending.popleft().result()
            if i % 50 == 0:
                print(f"{source.name}: {i} videos after {perf_counter() - start:.1f}s", flush=True)
        for job in pending:
            job.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--folder", type=Path, default=Path(".local/ctc"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--streams", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    reader = Reader(threads=args.threads)
    for source in args.sources:
        build(source, reader, args.folder, args.streams)


if __name__ == "__main__":
    main()
