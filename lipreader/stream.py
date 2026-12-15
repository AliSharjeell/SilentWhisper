"""Bounded streaming windows and automatic visual speech endpointing."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from .beam import candidates
from .faint_whisper import WhisperAcoustics, has_repetition_loop, score_candidate_acoustics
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
    audio_hints: tuple[tuple[str, float], ...] = ()
    acoustics: WhisperAcoustics | None = None

    def recognize(self, reader: Reader, english: English | None = None) -> Prediction:
        if hasattr(reader, "predict_features"):
            enc_feat, log_probs = reader.predict_features(self.crops)
        else:
            enc_feat, log_probs = None, reader.predict(self.crops)
        if self.whisper:
            log_probs = reader.adapt(log_probs, self.crops)
        stop = self.stop if self.stop is not None else len(self.crops)
        words = [w for w in decode(log_probs, reader.tokens) if self.start <= w.frame < stop]
        ranked = " ".join(w.text for w in words)

        # Hybrid CTC + Attention decoding on finalization (SW 2)
        if (
            self.final
            and enc_feat is not None
            and getattr(reader, "attention", None) is not None
            and not self.start
            and self.stop is None
        ):
            # Silence gate: if CTC emitted zero words and there is no faint-whisper audio,
            # do not let the autoregressive Attention decoder hallucinate filler sentences.
            if not words and not self.audio_hints:
                return Prediction([], "")
            hyps = reader.decode_hybrid(enc_feat, log_probs, beam_size=4) if words else []
            if hyps or self.audio_hints:
                # 1. Rank visual Hybrid CTC + Attention beams on their native unnormalized scale
                merged: dict[str, float] = {text: score for text, score in hyps}
                if ranked and ranked not in merged:
                    base_score = hyps[-1][1] if hyps else -2.0
                    merged[ranked] = base_score - 0.5
                cand_list = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)
                if self.acoustics is not None and self.acoustics.active and cand_list:
                    cand_list = [
                        (t, sc + score_candidate_acoustics(t, self.acoustics))
                        for t, sc in cand_list
                    ]
                    cand_list.sort(key=lambda kv: kv[1], reverse=True)

                vis_text = ""
                vis_score = -5.0
                if cand_list:
                    if english and len(cand_list) > 1:
                        lm_scores = english.scores([t for t, _ in cand_list])
                        if lm_scores is not None:
                            best_idx = int(
                                np.argmax(
                                    [
                                        sc + 0.06 * (float(lm) / max(1, len(txt.split())))
                                        for (txt, sc), lm in zip(cand_list, lm_scores, strict=True)
                                    ]
                                )
                            )
                            vis_text, vis_score = cand_list[best_idx]
                        else:
                            vis_text, vis_score = cand_list[0]
                    else:
                        vis_text, vis_score = cand_list[0]

                # 2. Confidence-calibrated & LM-guided Audio-Visual fusion (Faint Whisper Boost):
                # Compare per-word visual confidence + SmolLM2 fluency vs acoustic log-prob + SmolLM2.
                ranked = vis_text
                if self.audio_hints:
                    audio_text, audio_conf = max(self.audio_hints, key=lambda kv: kv[1])
                    if audio_text and audio_conf >= -0.85 and not has_repetition_loop(audio_text):
                        if not vis_text:
                            ranked = audio_text
                        elif audio_text != vis_text:
                            # Attention scores are already divided by eff_len**0.45, so divide by
                            # words**0.55 to restore true per-word log-prob scale against audio_conf.
                            vis_per_word = vis_score / (max(1, len(vis_text.split())) ** 0.55)
                            lm_bonus_a = 0.0
                            lm_bonus_v = 0.0
                            if english is not None:
                                pair_lm = english.scores([vis_text, audio_text])
                                if pair_lm is not None and len(pair_lm) == 2:
                                    lm_bonus_v = 0.15 * (float(pair_lm[0]) / max(1, len(vis_text.split())))
                                    lm_bonus_a = 0.15 * (float(pair_lm[1]) / max(1, len(audio_text.split())))
                            if (audio_conf - 0.05 + lm_bonus_a) > (vis_per_word + lm_bonus_v):
                                ranked = audio_text
                return Prediction(words, ranked)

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
    """Accumulate 25 Hz lip + jaw observations for 200+ WPM streaming endpointing."""

    limit = 160
    context = 24

    def __init__(
        self, threshold: float = 0.030, pause: int = 13, interval: int = 6, whisper=False
    ):
        self.threshold = threshold
        self.pause = pause
        self.interval = interval
        self.whisper = whisper
        self.reset()

    def reset(self):
        self.shapes = deque(maxlen=6)
        self.jaws = deque(maxlen=6)
        self.history = deque(maxlen=12)
        self.images = []
        self.missing = self.quiet = self.moving = self.start = self.last_draft = 0

    @property
    def active(self) -> bool:
        return bool(self.images)

    def finish(self) -> Window | None:
        window = None
        if self.active and self.moving >= 4 and len(self.images) > self.start + 4:
            window = Window(np.stack(self.images), True, self.start, whisper=self.whisper)
        self.reset()
        return window

    def _motion_energy(self, mouth: Mouth) -> float:
        """Combined lip + jaw articulation energy (captures fast mandibular drop)."""
        self.shapes.append(mouth.shape)
        if mouth.jaw is not None:
            self.jaws.append(mouth.jaw)
        if len(self.shapes) < 3:
            return 0.0
        lip_energy = float((np.ptp(self.shapes, axis=0) * [1.0, 0.6, 0.85, 0.8, 0.8]).max())
        jaw_energy = 0.0
        if len(self.jaws) >= 3:
            # Chin drop (nose->chin), jaw hinge width, lip->chin, nasion->chin
            jaw_ptp = np.ptp(self.jaws, axis=0) * [0.85, 0.50, 0.70, 0.75]
            jaw_energy = float(jaw_ptp.max())
        return max(lip_energy, jaw_energy)

    def step(self, mouth: Mouth | None) -> Window | None:
        if mouth is None:
            self.missing += 1
            if self.missing >= 7:
                return self.finish()
            if self.active:
                self.images.append(self.images[-1])
            return None

        self.missing = 0
        energy = self._motion_energy(mouth)
        threshold = 0.020 if self.whisper else self.threshold
        motion = energy >= threshold
        if motion:
            self.moving += 1
        elif not self.active:
            self.moving = 0
        if self.active:
            self.images.append(mouth.image)
        else:
            self.history.append(mouth.image)
            # Trigger one frame earlier when jaw+lip velocity spikes sharply (200+ WPM onset)
            onset_frames = 2 if energy >= threshold * 1.45 else 3
            if self.moving < onset_frames:
                return None
            self.images = list(self.history)
            self.history.clear()
        self.quiet = 0 if motion else self.quiet + 1
        # Snap-shut fast pause commit when jaw & lips drop to near-zero energy after clear speech
        fast_pause = (
            self.moving >= 10 and energy < threshold * 0.35 and self.quiet >= max(9, self.pause - 3)
        )
        if self.quiet >= self.pause or fast_pause:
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
            self.moving >= 4
            and length >= 14
            and length - self.last_draft >= self.interval
            and self.quiet < self.pause - 3
        ):
            self.last_draft = length
            return Window(np.stack(self.images), False, self.start, whisper=self.whisper)
        return None
