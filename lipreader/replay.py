"""Deterministic replay harness and scorecard for Silent Whisper 2.1 evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from .av_fusion import AVFusionSession
from .dictation import Paragraph
from .english import normalize
from .faint_whisper import SAMPLE_RATE, FaintWhisperASR, FaintWhisperMonitor
from .language import English
from .model import FPS, Reader
from .profile import Profile
from .stream import DEFAULT_POLICY, Segmenter, Window
from .terms import Terms
from .vision import Mouth
from .worker import Caption, Decoder, TraceEvent


@dataclass(frozen=True)
class EditBreakdown:
    substitutions: int
    deletions: int
    insertions: int
    ref_words: int

    @property
    def edits(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def wer(self) -> float:
        return (self.edits / self.ref_words) if self.ref_words > 0 else 0.0


def edit_breakdown(reference: str | Sequence[str], hypothesis: str | Sequence[str]) -> EditBreakdown:
    """Compute exact (substitutions, deletions, insertions) using lipreader.english.normalize."""
    ref = normalize(reference) if isinstance(reference, str) else list(reference)
    hyp = normalize(hypothesis) if isinstance(hypothesis, str) else list(hypothesis)
    n, m = len(ref), len(hyp)
    # dp[i][j] = (total_edits, subs, dels, ins)
    dp: list[list[tuple[int, int, int, int]]] = [
        [(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)
    ]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                e_sub, s_sub, d_sub, i_sub = dp[i - 1][j - 1]
                e_del, s_del, d_del, i_del = dp[i - 1][j]
                e_ins, s_ins, d_ins, i_ins = dp[i][j - 1]
                dp[i][j] = min(
                    (e_sub + 1, s_sub + 1, d_sub, i_sub),
                    (e_del + 1, s_del, d_del + 1, i_del),
                    (e_ins + 1, s_ins, d_ins, i_ins + 1),
                )
    _, subs, dels, ins = dp[n][m]
    return EditBreakdown(subs, dels, ins, n)


class RecordingWriter:
    """In-memory mock editor writer verifying exact notch/editor parity and focus safety."""

    def __init__(self):
        self.text = ""
        self.writes: list[str] = []
        self.blocked = False

    def disable(self) -> None:
        self.blocked = True

    def update(self, text: str) -> None:
        if self.blocked:
            return
        self.text = text
        self.writes.append(text)


@dataclass(frozen=True)
class ReplayResult:
    text: str
    notch_text: str
    writer_text: str
    captions: list[Caption]
    traces: list[TraceEvent]
    audio_reached: bool
    draft_replacements: int


def _seed_monitor(pcm: np.ndarray, start_time: float, sample_rate: int = SAMPLE_RATE) -> FaintWhisperMonitor:
    """Load deterministic synchronized PCM into FaintWhisperMonitor without opening hardware."""
    max_sec = max(30.0, pcm.size / float(sample_rate) + 2.0)
    monitor = FaintWhisperMonitor(sample_rate=sample_rate, max_seconds=max_sec)
    block = max(160, sample_rate // 20)  # 50 ms blocks
    pos = 0
    while pos < pcm.size:
        chunk = pcm[pos : pos + block]
        end_t = start_time + (pos + chunk.size) / float(sample_rate)
        monitor.push_block(chunk, input_rate=sample_rate, end_time=end_t)
        pos += chunk.size
    return monitor


def replay_turn(
    observations: Sequence[tuple[float, Mouth | None]],
    reader: Reader,
    english: English | None = None,
    *,
    pcm: np.ndarray | None = None,
    whisper_asr: FaintWhisperASR | None = None,
    av_fusion: AVFusionSession | None = None,
    profile: Profile | None = None,
    terms: Terms | None = None,
    mode: str = "desktop",
    threshold: float = 0.030,
    policy: str = DEFAULT_POLICY,
    early_cut_from: int | None = None,
    use_fair_raw_ctc: bool = True,
    use_hybrid_overlap: bool | None = None,
    use_acoustic_bonus: bool = True,
    use_lm_bonus: bool = True,
    session_id: int = 1,
    writer: RecordingWriter | None = None,
    reset_context: bool = True,
) -> ReplayResult:
    """Deterministically replay timestamped observations and optional PCM through three modes:

    - 'whole': decode all non-None crops as one human-bounded phrase (isolates model vs segmentation).
    - 'segmented': run Segmenter + Window synchronously (isolates boundary cuts and endpointing).
    - 'desktop': run full Segmenter -> Decoder worker -> Paragraph -> RecordingWriter pipeline.
    """
    if mode not in {"whole", "segmented", "desktop"}:
        raise ValueError(f"Unsupported replay mode: {mode}")

    if english is not None and reset_context:
        english.set_context("")
        if terms is not None:
            english.set_terms(terms)

    paragraph = Paragraph(profile or Profile(), terms or Terms())
    editor = writer if writer is not None else RecordingWriter()
    captions: list[Caption] = []
    traces: list[TraceEvent] = []
    audio_reached = False
    draft_replacements = 0
    prev_draft_words: list[str] = []

    t0 = float(observations[0][0]) if observations else 0.0
    monitor = _seed_monitor(pcm, t0) if (pcm is not None and pcm.size > 0) else None

    def attach_audio(win: Window) -> Window:
        nonlocal audio_reached
        updated = replace(
            win,
            policy=policy,
            use_fair_raw_ctc=use_fair_raw_ctc,
            use_hybrid_overlap=use_hybrid_overlap,
            use_acoustic_bonus=use_acoustic_bonus,
            use_lm_bonus=use_lm_bonus,
        )
        if monitor is None or not updated.final:
            return updated
        valid_mask: np.ndarray | None = None
        if updated.start_time is not None and updated.end_time is not None:
            sliced, valid_mask = monitor.snapshot_interval(updated.start_time, updated.end_time)
            if sliced.size == 0:
                sliced = monitor.snapshot(max(0.35, len(updated.crops) / float(FPS)))
                valid_mask = None
        else:
            sliced = monitor.snapshot(max(0.35, len(updated.crops) / float(FPS)))
        if sliced.size > 0:
            audio_reached = True
        return replace(updated, audio_pcm=sliced, audio_valid=valid_mask)

    def handle_caption(cap: Caption) -> None:
        nonlocal draft_replacements, prev_draft_words
        captions.append(cap)
        text = paragraph.revise(cap)
        cur_words = text.split()
        if not cap.final:
            # Count words previously displayed in draft that changed or disappeared.
            common = 0
            for a, b in zip(prev_draft_words, cur_words):
                if a != b:
                    break
                common += 1
            draft_replacements += max(0, len(prev_draft_words) - common)
            prev_draft_words = cur_words
        else:
            prev_draft_words = cur_words
            if english is not None:
                english.set_context(paragraph.context())
        editor.update(text)

    if mode == "whole":
        valid_obs = [(ts, m) for ts, m in observations if m is not None]
        if valid_obs:
            crops = np.stack([m.image for _, m in valid_obs])
            win = Window(
                crops,
                final=True,
                start_time=float(valid_obs[0][0]),
                end_time=float(valid_obs[-1][0]) + (1.0 / float(FPS)),
                abs_start=0,
                abs_stop=len(crops),
                segment_id=1,
                window_id=1,
                utterance_end=True,
                moving_frames=len(crops),
            )
            win = attach_audio(win)
            pred = win.recognize(reader, english, whisper_asr=whisper_asr, av_fusion=av_fusion)
            handle_caption(
                Caption(
                    pred,
                    True,
                    0.0,
                    float(valid_obs[-1][0]),
                    session_id=session_id,
                    segment_id=1,
                    window_id=1,
                    abs_start=0,
                    abs_stop=len(crops),
                    utterance_end=True,
                )
            )
            traces.append(
                TraceEvent(
                    session_id=session_id,
                    segment_id=1,
                    window_id=1,
                    abs_start=0,
                    abs_stop=len(crops),
                    own_start=0,
                    own_stop=len(crops),
                    final=True,
                    queue_ms=0.0,
                    decode_ms=0.0,
                    branch=pred.branch,
                    fallback_reason=pred.fallback_reason,
                    dropped_drafts=0,
                )
            )
    else:
        seg = Segmenter(
            threshold=threshold,
            early_cut_from=early_cut_from,
            policy=policy,
        )
        if mode == "desktop":
            decoder = Decoder(
                reader,
                handle_caption,
                english,
                whisper_asr=whisper_asr,
                av_fusion=av_fusion,
                session_id=session_id,
                trace=traces.append,
            )
            last_ts = t0
            try:
                for ts, mouth in observations:
                    last_ts = float(ts)
                    win = seg.step(mouth, timestamp=last_ts)
                    if win is not None:
                        decoder.submit(attach_audio(win), last_ts)
                tail = seg.finish()
                if tail is not None:
                    decoder.submit(attach_audio(tail), last_ts)
            finally:
                decoder.close()
        else:
            last_ts = t0
            for ts, mouth in observations:
                last_ts = float(ts)
                win = seg.step(mouth, timestamp=last_ts)
                if win is not None:
                    win = attach_audio(win)
                    pred = win.recognize(reader, english, whisper_asr=whisper_asr, av_fusion=av_fusion)
                    cap = Caption(
                        pred,
                        win.final,
                        0.0,
                        last_ts,
                        session_id=session_id,
                        segment_id=win.segment_id,
                        window_id=win.window_id,
                        abs_start=win.abs_start,
                        abs_stop=win.abs_stop or len(win.crops),
                        utterance_end=win.utterance_end,
                    )
                    handle_caption(cap)
                    traces.append(
                        TraceEvent(
                            session_id=session_id,
                            segment_id=win.segment_id,
                            window_id=win.window_id,
                            abs_start=win.abs_start,
                            abs_stop=win.abs_stop or len(win.crops),
                            own_start=win.own_abs_start,
                            own_stop=win.own_abs_stop,
                            final=win.final,
                            queue_ms=0.0,
                            decode_ms=0.0,
                            branch=pred.branch,
                            fallback_reason=pred.fallback_reason,
                            dropped_drafts=0,
                        )
                    )
            tail = seg.finish()
            if tail is not None:
                tail = attach_audio(tail)
                pred = tail.recognize(reader, english, whisper_asr=whisper_asr, av_fusion=av_fusion)
                cap = Caption(
                    pred,
                    True,
                    0.0,
                    last_ts,
                    session_id=session_id,
                    segment_id=tail.segment_id,
                    window_id=tail.window_id,
                    abs_start=tail.abs_start,
                    abs_stop=tail.abs_stop or len(tail.crops),
                    utterance_end=True,
                )
                handle_caption(cap)
                traces.append(
                    TraceEvent(
                        session_id=session_id,
                        segment_id=tail.segment_id,
                        window_id=tail.window_id,
                        abs_start=tail.abs_start,
                        abs_stop=tail.abs_stop or len(tail.crops),
                        own_start=tail.own_abs_start,
                        own_stop=tail.own_abs_stop,
                        final=True,
                        queue_ms=0.0,
                        decode_ms=0.0,
                        branch=pred.branch,
                        fallback_reason=pred.fallback_reason,
                        dropped_drafts=0,
                    )
                )

    notch_text = paragraph.committed if not paragraph.tentative else f"{paragraph.committed} {paragraph.tentative}".strip()
    return ReplayResult(
        text=notch_text,
        notch_text=notch_text,
        writer_text=editor.text,
        captions=captions,
        traces=traces,
        audio_reached=audio_reached,
        draft_replacements=draft_replacements,
    )
