"""Check source labels for voiced intervals before making whisper training splits.

A heuristic to reject strongly periodic speech in whisper-labeled source videos.
No acoustic values are passed to the visual encoder, adapter, or desktop app.
"""

import argparse
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt


def periodicity(source: Path):
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(source),
            "-vn",
            "-ar",
            "8000",
            "-ac",
            "1",
            "-f",
            "f32le",
            "-",
        ]
    )
    # Remove rumble and room hum that can dominate a close microphone.
    samples = sosfilt(
        butter(4, 120, "highpass", fs=8000, output="sos"), np.frombuffer(raw, dtype=np.float32)
    )
    frames = np.lib.stride_tricks.sliding_window_view(samples, 320)[::160]
    voiced = []
    # Compare each active 40 ms window with delayed copies 2.5 to 12 ms away.
    for i in range(0, len(frames), 1000):
        x = frames[i : i + 1000]
        x = x - x.mean(axis=1, keepdims=True)
        spec = np.fft.rfft(x, n=640)
        ac = np.fft.irfft(np.abs(spec) ** 2)
        ratio = ac[:, 20:97].max(axis=1) / np.maximum(ac[:, 0], 1e-9)
        voiced.extend(ratio > 0.48)
    return np.array(voiced)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    for path in parser.parse_args().sources:
        flags = periodicity(path)
        print(path.name, "strongly periodic fraction", round(flags.mean(), 3))
        np.save(path.with_suffix(".periodic.npy"), flags)
