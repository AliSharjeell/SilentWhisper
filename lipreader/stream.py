"""Bounded streaming windows, overlap hybrid alignment, and automatic visual speech endpointing."""

from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from .attention import Hypothesis, align_tokens_to_ctc
from .av_fusion import AVFusionSession, build_audio_valid_mask
from .beam import candidates
from .faint_whisper import (
    FaintWhisperASR,
    WhisperAcoustics,
    WhisperResult,
    analyze_whisper_acoustics,
    has_repetition_loop,
    score_candidate_acoustics,
    viseme_agreement,
)
from .language import English
from .model import FPS, Reader, Word, ctc_collapsed_tokens, decode
from .profile import Profile
from .vision import Mouth

DEFAULT_POLICY = "balanced"
VALID_POLICIES = frozenset({"instant", "balanced", "max_accuracy"})
_AUDIO_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="whisper-par")


@dataclass(frozen=True)
class Prediction:
    words: list[Word]
    ranked: str
    tentative: str = ""
    branch: str = "ctc"
    fallback_reason: str = ""
    candidates: tuple[str, ...] = ()
    audio_result: WhisperResult | None = None
    fusion_gate: float = 0.0

    @property
    def raw(self):
        return " ".join(w.text for w in self.words)

    def text(self, profile: Profile):
        # Apply personal edits locally to matching spans of `ranked` without ever clobbering
        # unrelated clauses or negations from `raw`.
        return profile.apply_to_choice(self.ranked, self.raw)


@dataclass(frozen=True)
class Window:
    crops: np.ndarray
    final: bool
    start: int = 0
    stop: int | None = None
    whisper: bool = False
    audio_hints: tuple[tuple[str, float], ...] = ()
    acoustics: WhisperAcoustics | None = None
    audio_pcm: np.ndarray | None = None
    audio_valid: np.ndarray | None = None
    abs_start: int = 0
    abs_stop: int | None = None
    start_time: float | None = None
    end_time: float | None = None
    segment_id: int = 0
    window_id: int = 0
    utterance_end: bool = True
    moving_frames: int | None = None
    policy: str = DEFAULT_POLICY
    use_fair_raw_ctc: bool = True
    use_hybrid_overlap: bool | None = None
    use_acoustic_bonus: bool = True
    use_lm_bonus: bool = True

    @property
    def own_abs_start(self) -> int:
        return self.abs_start + self.start

    @property
    def own_abs_stop(self) -> int:
        local_stop = self.stop if self.stop is not None else len(self.crops)
        return self.abs_start + local_stop

    def _visual_articulation_ok(self) -> bool:
        # When called directly in unit tests without Segmenter metadata, default to True.
        if self.moving_frames is None:
            return True
        return self.moving_frames >= 6

    def recognize(
        self,
        reader: Reader,
        english: English | None = None,
        *,
        whisper_asr: FaintWhisperASR | None = None,
        av_fusion: AVFusionSession | None = None,
        rank_observer: Callable[[list[tuple[str, float, float]]], None] | None = None,
    ) -> Prediction:
        # Check acoustic activity (<1 ms) FIRST so Whisper runs concurrently with visual encoding!
        acoustics = self.acoustics
        audio_hints = self.audio_hints
        audio_result: WhisperResult | None = None
        aud_enc: np.ndarray | None = None
        fusion_gate = 0.0
        used_av_fusion = False
        audio_future: Future[tuple[np.ndarray | None, WhisperResult | None]] | None = None

        if self.final and self.audio_pcm is not None and self.audio_pcm.size > 0:
            if acoustics is None:
                acoustics = analyze_whisper_acoustics(self.audio_pcm)
            if acoustics.active and whisper_asr is not None and whisper_asr.available:
                pcm_ref = self.audio_pcm
                need_decode = not audio_hints

                def _run_audio() -> tuple[np.ndarray | None, WhisperResult | None]:
                    enc = (
                        whisper_asr.encode_audio(pcm_ref)
                        if hasattr(whisper_asr, "encode_audio")
                        else None
                    )
                    res: WhisperResult | None = None
                    if need_decode:
                        if enc is not None and hasattr(whisper_asr, "transcribe_from_encoder"):
                            res = whisper_asr.transcribe_from_encoder(enc)
                        else:
                            res = whisper_asr.transcribe_detailed(pcm_ref)
                    return enc, res

                audio_future = _AUDIO_POOL.submit(_run_audio)

        if hasattr(reader, "predict_features"):
            enc_feat, log_probs = reader.predict_features(self.crops)
        else:
            enc_feat, log_probs = None, reader.predict(self.crops)
        if self.whisper:
            log_probs = reader.adapt(log_probs, self.crops)

        stop = self.stop if self.stop is not None else len(self.crops)
        words_all = decode(log_probs, reader.tokens)
        words = [w for w in words_all if self.start <= w.frame < stop]
        raw_owned = " ".join(w.text for w in words)
        raw_full = " ".join(w.text for w in words_all)
        is_overlap = bool(self.start or self.stop is not None)

        def _collect_audio() -> None:
            nonlocal audio_future, aud_enc, audio_result, audio_hints
            if audio_future is None:
                return
            aud_enc, audio_result = audio_future.result()
            audio_future = None
            if (
                not audio_hints
                and audio_result is not None
                and audio_result.text
                and audio_result.confidence >= -0.85
            ):
                audio_hints = ((audio_result.text, audio_result.confidence),)

        # Only block before visual beam search if AV fusion needs `aud_enc` to fuse encoder features.
        if (
            audio_future is not None
            and enc_feat is not None
            and av_fusion is not None
            and av_fusion.available
        ):
            _collect_audio()
            if aud_enc is not None:
                valid_25 = build_audio_valid_mask(
                    len(self.crops),
                    audio_valid_16k=self.audio_valid,
                    acoustics_active=bool(acoustics and acoustics.active),
                )
                av_out = av_fusion.fuse(enc_feat, aud_enc, valid_25)
                if av_out.used_fusion and av_out.fused_log_probs is not None:
                    enc_feat = av_out.fused_feat
                    log_probs = av_out.fused_log_probs
                    fusion_gate = float(av_out.gate.mean())
                    used_av_fusion = True
                    words_all = decode(log_probs, reader.tokens)
                    words = [w for w in words_all if self.start <= w.frame < stop]
                    raw_owned = " ".join(w.text for w in words)
                    raw_full = " ".join(w.text for w in words_all)

        # Policy "instant" stays on the fast CTC/ranker path.
        # On overlapping cuts, default to hybrid alignment automatically for SW3 visual weights
        # (trained with same-speaker long-form stitching, improving overlap cuts 139 -> 115),
        # while staying off by default on legacy SW2 weights (where mid-sentence cuts regressed).
        hybrid_overlap_on = (
            self.use_hybrid_overlap
            if self.use_hybrid_overlap is not None
            else (getattr(reader, "model_version", "sw2") == "sw3")
        )
        use_hybrid = (
            self.final
            and self.policy != "instant"
            and enc_feat is not None
            and getattr(reader, "attention", None) is not None
            and (not is_overlap or hybrid_overlap_on)
        )

        if use_hybrid:
            # Silence & bystander gate: if CTC sees zero words across the window, do not let
            # attention hallucinate filler, and require genuine visual articulation + stronger
            # audio confidence before permitting an audio rescue.
            if not words_all:
                _collect_audio()
                if not audio_hints or is_overlap:
                    return Prediction([], "", branch="silence_gate", audio_result=audio_result)
                audio_text, audio_conf = max(audio_hints, key=lambda kv: kv[1])
                acoustics_ok = acoustics is None or acoustics.active
                if (
                    audio_text
                    and acoustics_ok
                    and self._visual_articulation_ok()
                    and audio_conf >= -0.60
                    and not has_repetition_loop(audio_text)
                ):
                    return Prediction(
                        [],
                        audio_text,
                        branch="audio_rescue",
                        candidates=(audio_text,),
                        audio_result=audio_result,
                    )
                return Prediction(
                    [],
                    "",
                    branch="bystander_blocked",
                    fallback_reason="empty_ctc_insufficient_evidence",
                    audio_result=audio_result,
                )

            beam_size = 4
            if hasattr(reader, "decode_hybrid_hyps"):
                hyps_full = reader.decode_hybrid_hyps(enc_feat, log_probs, beam_size=beam_size)
            else:
                hyps_pairs = reader.decode_hybrid(enc_feat, log_probs, beam_size=beam_size)
                hyps_full = [Hypothesis(t, (), sc, sc, sc) for t, sc in hyps_pairs]

            # Build full-window candidate map preserving token IDs & native scores.
            merged: dict[str, Hypothesis] = {}
            for h in hyps_full:
                if h.text and h.text not in merged:
                    merged[h.text] = h

            # Give raw CTC a fair, exact joint score under the same attention + CTC model
            # rather than an arbitrary `last_beam - 0.5` penalty.
            if raw_full and raw_full not in merged:
                raw_hyp: Hypothesis | None = None
                if self.use_fair_raw_ctc and hasattr(reader, "score_sequence"):
                    raw_toks = ctc_collapsed_tokens(log_probs, reader.tokens)
                    if raw_toks:
                        raw_hyp = reader.score_sequence(enc_feat, log_probs, raw_toks)
                if raw_hyp is None:
                    base_score = hyps_full[-1].score if hyps_full else -2.0
                    raw_toks = ctc_collapsed_tokens(log_probs, reader.tokens)
                    raw_hyp = Hypothesis(raw_full, raw_toks, 0.0, 0.0, base_score - 0.5)
                merged[raw_hyp.text] = raw_hyp

            # Collect overlapped Whisper audio result now that visual beam search finished!
            _collect_audio()
            if merged or audio_hints:
                scored_cands: list[tuple[Hypothesis, float]] = [
                    (h, h.score) for h in merged.values()
                ]
                scored_cands.sort(key=lambda kv: kv[1], reverse=True)
                if (
                    self.use_acoustic_bonus
                    and acoustics is not None
                    and acoustics.active
                    and scored_cands
                ):
                    scored_cands = [
                        (h, sc + score_candidate_acoustics(h.text, acoustics))
                        for h, sc in scored_cands
                    ]
                    scored_cands.sort(key=lambda kv: kv[1], reverse=True)

                best_vis_hyp: Hypothesis | None = None
                vis_score = -5.0
                if scored_cands:
                    if self.use_lm_bonus and english and len(scored_cands) > 1:
                        lm_scores = english.scores([h.text for h, _ in scored_cands])
                        if lm_scores is not None:
                            if rank_observer is not None:
                                rank_observer([
                                    (h.text, float(score), float(lm))
                                    for (h, score), lm in zip(scored_cands, lm_scores, strict=True)
                                ])
                            # Match AttentionDecoder's len^0.45 normalization with a +2.5 nat/word
                            # English baseline so SmolLM2 resolves homophenes without favoring short
                            # deletions (cuts p3 WER ~3 pp & adds exact matches across all cohorts).
                            best_idx = int(
                                np.argmax(
                                    [
                                        sc
                                        + 0.18
                                        * (
                                            (float(lm) + 2.5 * max(1, len(h.text.split())))
                                            / (max(1, len(h.text.split())) ** 0.45)
                                        )
                                        for (h, sc), lm in zip(
                                            scored_cands, lm_scores, strict=True
                                        )
                                    ]
                                )
                            )
                            best_vis_hyp, vis_score = scored_cands[best_idx]
                        else:
                            best_vis_hyp, vis_score = scored_cands[0]
                    else:
                        best_vis_hyp, vis_score = scored_cands[0]

                vis_text = best_vis_hyp.text if best_vis_hyp is not None else ""
                candidate_texts = tuple(h.text for h, _ in scored_cands)

                # On overlapping windows (start > 0 or stop is not None), align the winning
                # full-window hybrid token sequence monotonically to CTC frames and emit ONLY
                # the words owned by [self.start, stop). Never splice unaligned audio into an overlap.
                if is_overlap:
                    if best_vis_hyp is not None and best_vis_hyp.tokens:
                        alignment = align_tokens_to_ctc(
                            log_probs, best_vis_hyp.tokens, reader.tokens
                        )
                        if alignment.ok:
                            owned_words = [
                                Word(aw.text, aw.start_frame, aw.score)
                                for aw in alignment.words
                                if self.start <= aw.start_frame < stop
                            ]
                            owned_text = " ".join(w.text for w in owned_words)
                            return Prediction(
                                words,
                                owned_text,
                                branch="hybrid_overlap",
                                candidates=candidate_texts,
                                audio_result=audio_result,
                            )
                        return Prediction(
                            words,
                            raw_owned,
                            branch="ctc_overlap_fallback",
                            fallback_reason=alignment.reason or "alignment_failed",
                            candidates=candidate_texts,
                            audio_result=audio_result,
                        )
                    return Prediction(
                        words,
                        raw_owned,
                        branch="ctc_overlap_fallback",
                        fallback_reason="no_token_ids",
                        candidates=candidate_texts,
                        audio_result=audio_result,
                    )

                # Untrimmed window: confidence-calibrated & LM-guided Audio-Visual fusion.
                ranked = vis_text
                if used_av_fusion:
                    branch = "av_fusion_raw_ctc" if (raw_full and vis_text == raw_full) else "av_fusion"
                else:
                    branch = "hybrid_raw_ctc" if (raw_full and vis_text == raw_full) else "hybrid_visual"
                if audio_hints:
                    audio_text, audio_conf = max(audio_hints, key=lambda kv: kv[1])
                    if (
                        audio_text
                        and audio_conf >= -0.85
                        and not has_repetition_loop(audio_text)
                    ):
                        if audio_text not in candidate_texts:
                            candidate_texts = (*candidate_texts, audio_text)
                        if not vis_text:
                            ranked = audio_text
                            branch = "audio_rescue"
                        elif audio_text != vis_text:
                            vis_per_word = vis_score / (max(1, len(vis_text.split())) ** 0.55)
                            v_agree = viseme_agreement(vis_text, audio_text)
                            # Bystander protection: block unrelated audio whose lip-shape sequence
                            # contradicts the visible speaker's articulation.
                            min_agree = 0.35 if vis_per_word < -1.8 else 0.42
                            if v_agree >= min_agree:
                                lm_bonus_a = 0.0
                                lm_bonus_v = 0.0
                                if self.use_lm_bonus and english is not None:
                                    pair_lm = english.scores([vis_text, audio_text])
                                    if pair_lm is not None and len(pair_lm) == 2:
                                        lm_bonus_v = 0.15 * (
                                            float(pair_lm[0]) / max(1, len(vis_text.split()))
                                        )
                                        lm_bonus_a = 0.15 * (
                                            float(pair_lm[1]) / max(1, len(audio_text.split()))
                                        )
                                if (audio_conf - 0.05 + lm_bonus_a) > (vis_per_word + lm_bonus_v):
                                    ranked = audio_text
                                    branch = "boost_audio"
                            else:
                                branch = "bystander_blocked"
                return Prediction(
                    words,
                    ranked,
                    branch=branch,
                    candidates=candidate_texts,
                    audio_result=audio_result,
                    fusion_gate=fusion_gate,
                )

        # Drafts and non-attention/legacy readers. At an overlap boundary without attention,
        # use CTC word timestamps so sentence-level reranking cannot bring back committed words.
        _collect_audio()
        ranked = raw_owned
        branch = "ctc_draft" if not self.final else "ctc_final"
        if english and words and not is_overlap:
            ranker = getattr(english, "ranker", None)
            if not self.whisper and ranker:
                scorer = english.scores if self.final else None
                ranked = ranker.read(log_probs, reader.tokens, scorer) or ranked
                branch = "ranker_final" if self.final else "ranker_draft"
            elif self.final:
                ranked = (
                    english.choose(candidates(log_probs, reader.tokens), whisper=self.whisper)
                    or ranked
                )
                branch = "lm_final"
        return Prediction(
            words,
            ranked,
            branch=branch,
            candidates=(ranked,) if ranked else (),
            audio_result=audio_result,
        )


class Segmenter:
    """Accumulate 25 Hz lip + jaw observations for 200+ WPM streaming endpointing."""

    limit = 160
    context = 24

    def __init__(
        self,
        threshold: float = 0.030,
        pause: int = 13,
        interval: int = 6,
        whisper: bool = False,
        early_cut_from: int | None = None,
        policy: str = DEFAULT_POLICY,
    ):
        self.threshold = threshold
        self.pause = pause
        self.interval = interval
        self.whisper = whisper
        self.early_cut_from = early_cut_from
        self.policy = policy if policy in VALID_POLICIES else DEFAULT_POLICY
        self.segment_id = 0
        self.window_seq = 0
        self._total_steps = 0
        self.reset()

    def reset(self):
        self.shapes = deque(maxlen=6)
        self.jaws = deque(maxlen=6)
        self.history: deque[tuple[np.ndarray, float | None]] = deque(maxlen=12)
        self.images: list[np.ndarray] = []
        self.timestamps: list[float | None] = []
        self.missing = self.quiet = self.moving = self.start = self.last_draft = 0
        self.win_abs_start = 0

    @property
    def active(self) -> bool:
        return bool(self.images)

    def _window_time_bounds(self) -> tuple[float | None, float | None]:
        valid = [t for t in self.timestamps if t is not None]
        if not valid:
            return None, None
        return float(valid[0]), float(valid[-1]) + (1.0 / float(FPS))

    def finish(self) -> Window | None:
        window = None
        min_required = self.start if self.start > 0 else 4
        if self.active and self.moving >= 4 and len(self.images) > min_required:
            self.window_seq += 1
            t0, t1 = self._window_time_bounds()
            window = Window(
                np.stack(self.images),
                True,
                self.start,
                None,
                whisper=self.whisper,
                abs_start=self.win_abs_start,
                abs_stop=self.win_abs_start + len(self.images),
                start_time=t0,
                end_time=t1,
                segment_id=self.segment_id,
                window_id=self.window_seq,
                utterance_end=True,
                moving_frames=self.moving,
                policy=self.policy,
            )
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

    def step(self, mouth: Mouth | None, timestamp: float | None = None) -> Window | None:
        self._total_steps += 1
        if mouth is None:
            self.missing += 1
            if self.missing >= 7:
                return self.finish()
            if self.active:
                self.images.append(self.images[-1])
                self.timestamps.append(timestamp)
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
            self.timestamps.append(timestamp)
        else:
            self.history.append((mouth.image, timestamp))
            # Trigger one frame earlier when jaw+lip velocity spikes sharply (200+ WPM onset)
            onset_frames = 2 if energy >= threshold * 1.45 else 3
            if self.moving < onset_frames:
                return None
            self.segment_id += 1
            self.images = [img for img, _ in self.history]
            self.timestamps = [ts for _, ts in self.history]
            self.win_abs_start = 0
            self.history.clear()
        self.quiet = 0 if motion else self.quiet + 1
        # Snap-shut fast pause commit when jaw & lips drop to near-zero energy after clear speech
        fast_pause = (
            self.moving >= 10
            and energy < threshold * 0.35
            and self.quiet >= max(9, self.pause - 3)
        )
        if self.quiet >= self.pause or fast_pause:
            return self.finish()

        length = len(self.images)
        # Optional pause-aware early cut inside a bounded search region before hard 160-frame limit.
        early_cut = (
            self.early_cut_from is not None
            and length >= self.early_cut_from
            and length > self.start + self.context + 8
            and self.quiet >= 5
            and energy < threshold * 0.55
        )
        if length >= self.limit or early_cut:
            # Each side sees nearly a second beyond the cut. Only commit words
            # whose first aligned piece falls in the portion owned by this window.
            cut = length - self.context
            self.window_seq += 1
            t0, t1 = self._window_time_bounds()
            result = Window(
                np.stack(self.images),
                True,
                self.start,
                cut,
                self.whisper,
                abs_start=self.win_abs_start,
                abs_stop=self.win_abs_start + length,
                start_time=t0,
                end_time=t1,
                segment_id=self.segment_id,
                window_id=self.window_seq,
                utterance_end=False,
                moving_frames=self.moving,
                policy=self.policy,
            )
            shift = cut - self.context
            self.images = self.images[shift:]
            self.timestamps = self.timestamps[shift:]
            self.win_abs_start += shift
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
            self.window_seq += 1
            t0, t1 = self._window_time_bounds()
            return Window(
                np.stack(self.images),
                False,
                self.start,
                whisper=self.whisper,
                abs_start=self.win_abs_start,
                abs_stop=self.win_abs_start + length,
                start_time=t0,
                end_time=t1,
                segment_id=self.segment_id,
                window_id=self.window_seq,
                utterance_end=False,
                moving_frames=self.moving,
                policy=self.policy,
            )
        return None
