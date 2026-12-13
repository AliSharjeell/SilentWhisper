"""Analyze short, single-utterance clips and fit a local correction profile."""

from pathlib import Path

import numpy as np

from .english import errors, normalize
from .model import MAX_FRAMES, Reader
from .profile import Profile
from .stream import Segmenter, Window
from .video import extract
from .vision import Mouth


def clip(path: Path) -> list[Mouth | None]:
    mouths = extract(path)
    if len(mouths) > MAX_FRAMES:
        raise ValueError("Use streaming mode for clips over 20 seconds")
    if not mouths or not any(mouths):
        raise ValueError(f"No face tracked in {path.name}")
    return mouths


def whole(mouths: list[Mouth | None]) -> Window:
    # Hold the nearest valid image for the short gaps inside a labeled phrase.
    good = np.flatnonzero([m is not None for m in mouths])
    if not good.size:
        raise ValueError("No visible face in clip")
    images = []
    for i, mouth in enumerate(mouths):
        if mouth is None:
            mouth = mouths[good[np.argmin(abs(good - i))]]
        images.append(mouth.image)
    return Window(np.stack(images), True)


def endpoints(mouths: list[Mouth | None]) -> list[Window]:
    detector = Segmenter()
    windows = []
    for mouth in mouths:
        window = detector.step(mouth)
        if window and window.final:
            windows.append(window)
    last = detector.finish()
    if last:
        windows.append(last)
    return windows


def fit(paths: list[Path], reader: Reader, profile: Profile):
    """Use only explicitly selected labels and keep the blind test reserved."""
    mistakes = total = 0
    for path in paths:
        if path.stem.casefold() == "test":
            raise ValueError("The unlabeled test clip is reserved for evaluation")
        label = path.stem.replace("_", " ")
        reference = normalize(label)
        if not reference:
            raise ValueError(f"Empty label for {path.name}")
        mouths = clip(path)
        window = whole(mouths)
        raw = reader.read(window.crops)
        count = errors(reference, normalize(raw))
        mistakes += count
        total += len(reference)
        print(f"Label: {label}\n  Raw: {raw} ({count}/{len(reference)} word errors)")
        # Learn nearby crop durations, including the live detector's cut.
        variants = {raw}
        cuts = endpoints(mouths)
        if len(cuts) == 1:
            variants.add(reader.read(cuts[0].crops))
        variants.add(reader.read(window.crops[:, :, ::-1]))
        for hypothesis in sorted(variants):
            profile.learn(hypothesis, label)
        print(f"  Fitted replay: {profile.apply(raw)}")
    print(f"Raw calibration WER: {mistakes}/{total} = {mistakes / total:.1%}")
    print(f"Local corrections: {len(profile.examples)} (training examples, not a test score)")
    profile.save()
