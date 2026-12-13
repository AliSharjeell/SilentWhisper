"""Compare two decoders on a fixed LRS3 slice. Requires pyarrow, see README."""

import argparse
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from lipreader.beam import candidates
from lipreader.english import errors, normalize
from lipreader.language import English
from lipreader.model import Reader, greedy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    reader = Reader()
    lm = English()
    total, raw_errors, scored_errors, count = 0, 0, 0, 0
    visual_times, score_times = [], []
    source = pq.ParquetFile(args.parquet)
    for index, batch in enumerate(source.iter_batches(batch_size=1, columns=["video", "label"])):
        if index < args.offset:
            continue
        if count >= args.count:
            break
        video = batch.column("video")[0]
        h, w = len(video[0]), len(video[0][0])
        pixels = video.values.flatten().flatten().to_numpy().reshape(len(video), h, w)
        y, x = (h - 88) // 2, (w - 88) // 2
        start = perf_counter()
        log_probs = reader.predict(pixels[:, y : y + 88, x : x + 88])
        raw = greedy(log_probs, reader.tokens)
        middle = perf_counter()
        scored = lm.choose(candidates(log_probs, reader.tokens))
        end = perf_counter()
        visual_times.append(middle - start)
        score_times.append(end - middle)
        reference = normalize(batch.column("label")[0].as_py())
        total += len(reference)
        raw_errors += errors(reference, normalize(raw))
        scored_errors += errors(reference, normalize(scored))
        count += 1
        if count % 20 == 0 or count == args.count:
            print(
                f"{count} clips, {total} reference words | "
                f"greedy {raw_errors} ({raw_errors / total:.1%}) | "
                f"rescored {scored_errors} ({scored_errors / total:.1%})",
                flush=True,
            )
    print(
        f"Median CPU time: vision {statistics.median(visual_times):.3f}s, "
        f"reranking {statistics.median(score_times):.3f}s"
    )


if __name__ == "__main__":
    main()
