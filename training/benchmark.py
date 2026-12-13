"""Cache the untouched portion of the LRS3 benchmark, outside the training tree."""

import argparse
from pathlib import Path

import pyarrow.parquet as pq

from lipreader.model import Reader

from .cache import encode
from .data import Clip, center
from .fetch import DATA


def held_out(path: Path, skip: int):
    source = pq.ParquetFile(path)
    for number, batch in enumerate(source.iter_batches(batch_size=1, columns=["video", "label"])):
        if number < skip:
            continue
        video = batch.column("video")[0]
        shape = len(video), len(video[0]), len(video[0][0])
        pixels = video.values.flatten().flatten().to_numpy().reshape(shape)
        yield Clip(
            f"benchmark/{number}",
            "benchmark",
            center(pixels),
            batch.column("label")[0].as_py(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--skip", type=int, default=100)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    output = DATA / "benchmark"
    output.mkdir(exist_ok=True, parents=True)
    reader = Reader(threads=args.threads)
    for i, clip in enumerate(held_out(args.path, args.skip), start=1):
        encode(clip, reader, output)
        if i % 50 == 0:
            print(i, "held-out clips cached", flush=True)
