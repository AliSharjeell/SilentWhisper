"""Command-line entry points for the desktop app and offline evaluation."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from threading import Event
from time import perf_counter

import cv2

from .clips import clip, fit, whole
from .language import English
from .live import listen
from .model import Reader
from .profile import Profile
from .worker import Caption


def main():
    parser = argparse.ArgumentParser(prog="python -m lipreader")
    parser.add_argument("--threads", type=int, choices=range(1, 21), default=8)
    sub = parser.add_subparsers(dest="mode")
    app = sub.add_parser("app", help="Open the desktop dictation window")
    app.add_argument("--camera", type=int, default=0)
    app.add_argument("--video", type=Path, help="Try the app with a local video")
    train = sub.add_parser("fit", help="Learn corrections from named clips")
    train.add_argument("videos", nargs="+", type=Path)
    train.add_argument("--reset", action="store_true", help="Replace existing corrections")
    read = sub.add_parser("read", help="Read a single short clip")
    read.add_argument("video", type=Path)
    read.add_argument("--raw", action="store_true", help="Use only greedy visual decoding")
    stream = sub.add_parser("stream", help="Emit draft and final caption events as JSON lines")
    stream.add_argument("--camera", type=int, default=0)
    stream.add_argument("--video", type=Path, help="Replay a video instead of the webcam")
    stream.add_argument("--raw", action="store_true", help="Greedy decoder only")
    for command in (app, read, stream):
        command.add_argument(
            "--whisper", action="store_true", help="Use the trained whisper adapter"
        )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.mode == "fit":
        fit(args.videos, Reader(args.threads), Profile() if args.reset else Profile.load())
    elif args.mode == "read":
        reader = Reader(args.threads)
        english = None if args.raw else English()
        profile = Profile() if args.raw else Profile.load()
        start = perf_counter()
        window = replace(whole(clip(args.video)), whisper=args.whisper)
        prepared = perf_counter()
        prediction = window.recognize(reader, english)
        end = perf_counter()
        print(prediction.text(profile))
        print(
            f"{len(window.crops)} frames, tracking {prepared - start:.2f}s, "
            f"prediction {end - prepared:.2f}s",
            file=sys.stderr,
        )
    elif args.mode == "stream":
        profile = Profile() if args.raw else Profile.load()

        def emit(caption: Caption):
            print(
                json.dumps(
                    {
                        "time": round(caption.at, 2),
                        "final": caption.final,
                        "text": caption.prediction.text(profile),
                        "raw": caption.prediction.raw,
                        "decode_ms": round(caption.elapsed * 1000),
                    }
                ),
                flush=True,
            )

        try:
            listen(
                Reader(args.threads),
                None if args.raw else English(),
                emit,
                Event(),
                camera=args.camera,
                video=args.video,
                whisper=lambda: args.whisper,
            )
        except KeyboardInterrupt:
            pass
    else:
        from .desktop import show

        show(
            args.threads,
            getattr(args, "camera", 0),
            getattr(args, "video", None),
            getattr(args, "whisper", False),
        )


if __name__ == "__main__":
    main()
