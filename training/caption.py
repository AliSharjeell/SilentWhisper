"""Offline weak labeling for external English sources lacking timed captions.

This preparation utility uses the source soundtrack only. The visual training
process consumes a separate file of timestamps plus grayscale mouth crops.
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--labeler", type=Path, default=Path(".local/labeler"))
    args = parser.parse_args()
    model = WhisperModel(str(args.labeler), device="cpu", compute_type="int8", cpu_threads=4)
    mono = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(args.source),
            "-vn",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "f32le",
            "-",
        ]
    )
    segments, _ = model.transcribe(
        np.frombuffer(mono, np.float32),
        language="en",
        word_timestamps=True,
        condition_on_previous_text=False,
        temperature=0,
        beam_size=3,
    )
    with args.source.with_suffix(".jsonl").open("w", encoding="utf-8") as output:
        for index, segment in enumerate(segments):
            record = {
                "start": segment.start,
                "end": segment.end,
                "no_speech": segment.no_speech_prob,
                "logprob": segment.avg_logprob,
                "compression": segment.compression_ratio,
                "words": [[w.start, w.end, w.probability, w.word] for w in segment.words],
            }
            print(json.dumps(record), file=output, flush=True)
            if index % 10 == 0:
                print(f"{args.source.name}: labeled through {segment.end:.1f}s", flush=True)


if __name__ == "__main__":
    main()
