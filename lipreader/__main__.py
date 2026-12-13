"""Command-line entry points for the desktop app and offline evaluation."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import cv2

from .clips import clip, fit, whole
from .language import English
from .model import Reader
from .profile import Profile


def main():
    parser = argparse.ArgumentParser(prog="python -m lipreader")
    parser.add_argument("--threads", type=int, choices=range(1, 21), default=8)
    sub = parser.add_subparsers(dest="mode")
    train = sub.add_parser("fit", help="Learn corrections from named clips")
    train.add_argument("videos", nargs="+", type=Path)
    train.add_argument("--reset", action="store_true", help="Replace existing corrections")
    read = sub.add_parser("read", help="Read a single short clip")
    read.add_argument("video", type=Path)
    read.add_argument("--raw", action="store_true", help="Disable personal corrections")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.mode == "fit":
        fit(args.videos, Reader(args.threads), Profile() if args.reset else Profile.load())
    elif args.mode == "read":
        reader = Reader(args.threads)
        english = None if args.raw else English()
        profile = Profile() if args.raw else Profile.load()
        start = perf_counter()
        window = whole(clip(args.video))
        prepared = perf_counter()
        prediction = window.recognize(reader, english)
        end = perf_counter()
        print(prediction.text(profile))
        print(
            f"{len(window.crops)} frames, tracking {prepared - start:.2f}s, "
            f"prediction {end - prepared:.2f}s",
            file=sys.stderr,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
