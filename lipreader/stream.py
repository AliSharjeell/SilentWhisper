"""Bounded streaming windows and automatic visual speech endpointing."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from .beam import candidates
from .language import English
from .model import Reader, Word, decode
from .profile import Profile
from .vision import Mouth


@dataclass(frozen=True)
class Prediction:
    words: list[Word]
    ranked: str

    @property
    def raw(self):
        return " ".join(w.text for w in self.words)

    def text(self, profile: Profile):
        # Prefer an observed, context-matched personal correction to the LM.
        corrected = profile.apply(self.raw)
        return corrected if corrected != self.raw else profile.apply(self.ranked)


@dataclass(frozen=True)
class Window:
    crops: np.ndarray
    final: bool
    start: int = 0
    stop: int | None = None
    whisper: bool = False

    def recognize(self, reader: Reader, english: English | None = None) -> Prediction:
        log_probs = reader.predict(self.crops)
        if self.whisper:
            log_probs = reader.adapt(log_probs, self.crops)
        stop = self.stop if self.stop is not None else len(self.crops)
        words = [w for w in decode(log_probs, reader.tokens) if self.start <= w.frame < stop]
        ranked = " ".join(w.text for w in words)
        # Keep drafts fast. At an overlap boundary use word timestamps, so
        # sentence-level reranking cannot bring back an already committed word.
        if english and words and not self.start and self.stop is None:
            ranker = getattr(english, "ranker", None)
            if not self.whisper and ranker:
                scorer = english.scores if self.final else None
                ranked = ranker.read(log_probs, reader.tokens, scorer) or ranked
            elif self.final:
                ranked = (
                    english.choose(candidates(log_probs, reader.tokens), whisper=self.whisper)
                    or ranked
                )
        return Prediction(words, ranked)


class Segmenter:
    """Accumulate 25 Hz observations. A pause commits the current draft."""

    limit = 160
    context = 24

    def __init__(
        self, threshold: float = 0.032, pause: int = 20, interval: int = 10, whisper=False
    ):
        self.threshold = threshold
        self.pause = pause
        self.interval = interval
        self.whisper = whisper
        self.reset()

    def reset(self):
        self.shapes = deque(maxlen=6)
        self.history = deque(maxlen=14)
        self.images = []
        self.missing = self.quiet = self.moving = self.start = self.last_draft = 0

    @property
    def active(self) -> bool:
        return bool(self.images)

    def finish(self) -> Window | None:
        window = None
        if self.active and self.moving >= 5 and len(self.images) > self.start + 5:
            window = Window(np.stack(self.images), True, self.start, whisper=self.whisper)
        self.reset()
        return window

    def step(self, mouth: Mouth | None) -> Window | None:
        if mouth is None:
            self.missing += 1
            if self.missing >= 7:
                return self.finish()
            if self.active:
                self.images.append(self.images[-1])
            return None

        self.missing = 0
        self.shapes.append(mouth.shape)
        change = np.ptp(self.shapes, axis=0) * [1, 0.6, 0.85, 0.8, 0.8]
        threshold = 0.022 if self.whisper else self.threshold
        motion = len(self.shapes) >= 3 and change.max() >= threshold
        if motion:
            self.moving += 1
        elif not self.active:
            self.moving = 0
        if self.active:
            self.images.append(mouth.image)
        else:
            self.history.append(mouth.image)
            if self.moving < 3:
                return None
            self.images = list(self.history)
            self.history.clear()
        self.quiet = 0 if motion else self.quiet + 1
        if self.quiet >= self.pause:
            return self.finish()
        length = len(self.images)
        if length >= self.limit:
            # Each side sees nearly a second beyond the cut. Only commit words
            # whose first piece falls in the portion owned by this window.
            cut = length - self.context
            result = Window(np.stack(self.images), True, self.start, cut, self.whisper)
            self.images = self.images[cut - self.context :]
            self.start = self.context
            self.last_draft = len(self.images)
            return result
        if (
            self.moving >= 5
            and length >= 19
            and length - self.last_draft >= self.interval
            and self.quiet < self.pause - 4
        ):
            self.last_draft = length
            return Window(np.stack(self.images), False, self.start, whisper=self.whisper)
        return None
