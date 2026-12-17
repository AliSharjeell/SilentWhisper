"""Silent Whisper 4 data contracts, speaker-safe stitching, split isolation, and statistical gates.

Enforces the two pre-training invariants and evaluation rules from docs/silent-whisper-4.md:
  1. Never stitch clips unless explicit speaker_id + session_id + camera_id + mode all match.
     Two speakers sharing a filename prefix (e.g., storm_p1_* and storm_p2_*) can never be joined.
  2. Fail loudly on prompt/family/hash/speaker leakage across splits or silent source dropouts.
  3. Measure critical meaning errors (negations, numbers, identifiers) and 10,000-resample paired
     speaker bootstrap intervals before promoting any v4 checkpoint.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lipreader.english import normalize

STITCH_REQUIRED_KEYS = ("speaker_id", "session_id", "camera_id", "mode")

NEGATION_WORDS = frozenset(
    {
        "no",
        "not",
        "never",
        "none",
        "nothing",
        "nobody",
        "neither",
        "nor",
        "dont",
        "don't",
        "wont",
        "won't",
        "cant",
        "can't",
        "cannot",
        "shouldnt",
        "shouldn't",
        "wouldnt",
        "wouldn't",
        "couldnt",
        "couldn't",
        "didnt",
        "didn't",
        "doesnt",
        "doesn't",
        "isnt",
        "isn't",
        "arent",
        "aren't",
        "wasnt",
        "wasn't",
        "werent",
        "weren't",
        "havent",
        "haven't",
        "hasnt",
        "hasn't",
        "without",
    }
)

NUMBER_WORDS = frozenset(
    {
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "seventy",
        "eighty",
        "ninety",
        "hundred",
        "thousand",
        "million",
        "first",
        "second",
        "third",
        "fourth",
        "fifth",
    }
)

PILOT_MIN_MOUTH_WIDTH_PX = 64.0
PILOT_MIN_TRACKING_RATIO = 0.95
PILOT_MAX_SYNC_ERROR_FRAMES = 2.0


def _clean_key_part(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if not text or text.lower() in {"unknown", "none", "null", "na", "n/a"}:
        return ""
    return text


def infer_explicit_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """Normalize explicit speaker/session/camera/mode keys without unsafe prefix heuristics.

    Migrates known legacy archive schemas (e.g. stormhacks `speaker: p1` + `session_key: storm_p1`)
    into explicit v4 fields while refusing to guess when speaker identity is absent.
    """
    out = dict(meta)
    source = _clean_key_part(out.get("source"))
    prompt_id = _clean_key_part(out.get("prompt_id") or out.get("id"))

    speaker_id = _clean_key_part(out.get("speaker_id"))
    if not speaker_id:
        legacy_spk = _clean_key_part(out.get("speaker"))
        if legacy_spk:
            if source == "stormhacks_silent" or prompt_id.startswith("storm_"):
                speaker_id = f"storm_{legacy_spk.lower()}"
            else:
                speaker_id = legacy_spk.lower()
        elif prompt_id.startswith("storm_"):
            # Legacy filename format: storm_p1_... / storm_p2_... / storm_p3_...
            parts = prompt_id.split("_")
            if len(parts) >= 2 and re.fullmatch(r"p\d+", parts[1].lower()):
                speaker_id = f"storm_{parts[1].lower()}"

    session_id = _clean_key_part(out.get("session_id") or out.get("session_key"))
    if not session_id and speaker_id and source == "stormhacks_silent":
        session_id = f"{speaker_id}_s1"

    camera_id = _clean_key_part(out.get("camera_id"))
    if not camera_id and speaker_id and source in {"stormhacks_silent", "confusable_100"}:
        camera_id = f"{speaker_id}_cam"

    mode = _clean_key_part(out.get("mode"))
    if not mode and source in {"stormhacks_silent", "confusable_100", "heard"}:
        mode = "silent"

    if speaker_id:
        out["speaker_id"] = speaker_id
    if session_id:
        out["session_id"] = session_id
    if camera_id:
        out["camera_id"] = camera_id
    if mode:
        out["mode"] = mode
    return out


def make_stitch_key(meta: dict[str, Any]) -> str | None:
    """Return explicit `speaker_id|session_id|camera_id|mode` stitch key, or None if incomplete.

    Per docs/silent-whisper-4.md, stitching MUST be skipped if any key is unavailable or
    `allow_stitch` is explicitly False.
    """
    if meta.get("allow_stitch") is False:
        return None
    parts = [_clean_key_part(meta.get(k)) for k in STITCH_REQUIRED_KEYS]
    if any(not p for p in parts):
        return None
    return "|".join(parts)


def can_stitch_records(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Return True iff two records are provably from the same speaker, session, camera, and mode."""
    ka = make_stitch_key(a)
    kb = make_stitch_key(b)
    if ka is None or kb is None:
        return False
    return ka == kb


def normalized_prompt_key(text: str) -> tuple[str, ...]:
    return tuple(normalize(text))


def content_hash(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("ascii"))
    h.update(str(arr.dtype).encode("ascii"))
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


@dataclass
class SplitAuditReport:
    ok: bool
    counts: dict[str, int] = field(default_factory=dict)
    source_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    prompt_overlaps: list[dict[str, Any]] = field(default_factory=list)
    family_overlaps: list[dict[str, Any]] = field(default_factory=list)
    speaker_overlaps: list[dict[str, Any]] = field(default_factory=list)
    hash_overlaps: list[dict[str, Any]] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)


def audit_split_isolation(
    splits: dict[str, list[dict[str, Any]]],
    *,
    require_disjoint_prompts: bool = True,
    require_disjoint_families: bool = True,
    require_disjoint_speakers: bool = False,
) -> SplitAuditReport:
    """Check prompt, prompt_family, speaker_id, and source_hash isolation across named splits."""
    report = SplitAuditReport(ok=True)
    prompt_sets: dict[str, set[tuple[str, ...]]] = {}
    family_sets: dict[str, set[str]] = {}
    speaker_sets: dict[str, set[str]] = {}
    hash_sets: dict[str, set[str]] = {}

    for split_name, records in splits.items():
        report.counts[split_name] = len(records)
        src_counter: Counter[str] = Counter()
        p_set: set[tuple[str, ...]] = set()
        f_set: set[str] = set()
        s_set: set[str] = set()
        h_set: set[str] = set()
        for rec in records:
            src_counter[_clean_key_part(rec.get("source")) or "unknown"] += 1
            text = str(rec.get("text") or rec.get("target") or "").strip()
            pk = normalized_prompt_key(text)
            if pk:
                p_set.add(pk)
            fam = _clean_key_part(rec.get("prompt_family"))
            if fam:
                f_set.add(fam)
            spk = _clean_key_part(rec.get("speaker_id"))
            if spk:
                s_set.add(spk)
            sh = _clean_key_part(rec.get("source_hash"))
            if sh:
                h_set.add(sh)
        report.source_counts[split_name] = dict(src_counter)
        prompt_sets[split_name] = p_set
        family_sets[split_name] = f_set
        speaker_sets[split_name] = s_set
        hash_sets[split_name] = h_set

    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            p_ov = sorted(" ".join(p) for p in (prompt_sets[a] & prompt_sets[b]))
            if p_ov:
                report.prompt_overlaps.append({"pair": [a, b], "count": len(p_ov), "examples": p_ov[:5]})
                if require_disjoint_prompts:
                    report.violations.append(f"Prompt overlap between {a} and {b}: {len(p_ov)} shared ({p_ov[:3]})")

            f_ov = sorted(family_sets[a] & family_sets[b])
            if f_ov:
                report.family_overlaps.append({"pair": [a, b], "count": len(f_ov), "examples": f_ov[:5]})
                if require_disjoint_families:
                    report.violations.append(f"Prompt-family overlap between {a} and {b}: {len(f_ov)} shared ({f_ov[:3]})")

            s_ov = sorted(speaker_sets[a] & speaker_sets[b])
            if s_ov:
                report.speaker_overlaps.append({"pair": [a, b], "count": len(s_ov), "examples": s_ov[:5]})
                if require_disjoint_speakers:
                    report.violations.append(f"Speaker overlap between {a} and {b}: {len(s_ov)} shared ({s_ov[:3]})")

            h_ov = sorted(hash_sets[a] & hash_sets[b])
            if h_ov:
                report.hash_overlaps.append({"pair": [a, b], "count": len(h_ov), "examples": h_ov[:5]})
                report.violations.append(f"Source-hash overlap between {a} and {b}: {len(h_ov)} identical clips")

    report.ok = len(report.violations) == 0
    return report


def assert_required_sources(loaded_counts: dict[str, int], required_minimums: dict[str, int]) -> None:
    """Fail loudly if any requested data source silently dropped below its required clip count."""
    failures: list[str] = []
    for src, minimum in required_minimums.items():
        actual = int(loaded_counts.get(src, 0))
        if actual < int(minimum):
            failures.append(f"{src}: loaded {actual} < required minimum {minimum}")
    if failures:
        raise RuntimeError("Required training source(s) dropped out: " + "; ".join(failures))


def detect_critical_errors(reference: str, hypothesis: str) -> dict[str, Any]:
    """Flag high-risk meaning errors: negation flips, number/port mismatches, and dropped identifiers."""
    ref_raw = reference.strip()
    hyp_raw = hypothesis.strip()
    ref_norm = normalize(ref_raw)
    hyp_norm = normalize(hyp_raw)

    ref_neg = [w for w in ref_norm if w in NEGATION_WORDS]
    hyp_neg = [w for w in hyp_norm if w in NEGATION_WORDS]
    negation_flip = (len(ref_neg) > 0) != (len(hyp_neg) > 0) or (Counter(ref_neg) != Counter(hyp_neg))

    ref_nums = [w for w in ref_norm if w in NUMBER_WORDS or any(ch.isdigit() for ch in w)]
    hyp_nums = [w for w in hyp_norm if w in NUMBER_WORDS or any(ch.isdigit() for ch in w)]
    number_mismatch = Counter(ref_nums) != Counter(hyp_nums)

    # Identifiers: snake_case, camelCase, dotted/slashed symbols in raw reference.
    id_tokens = re.findall(r"\b(?:[a-z]+_[a-z0-9_]+|[a-z]+[A-Z][A-Za-z0-9]*)\b", ref_raw)
    missing_identifiers: list[str] = []
    hyp_compact = re.sub(r"[^a-z0-9]", "", hyp_raw.lower())
    for tok in id_tokens:
        if re.sub(r"[^a-z0-9]", "", tok.lower()) not in hyp_compact:
            missing_identifiers.append(tok)

    any_critical = bool(negation_flip or number_mismatch or missing_identifiers)
    return {
        "critical": any_critical,
        "negationFlip": negation_flip,
        "numberMismatch": number_mismatch,
        "missingIdentifiers": missing_identifiers,
    }


def paired_speaker_bootstrap(
    speaker_scores: dict[str, tuple[float, float]],
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap over speakers for `(baseline_wer, candidate_wer)` -> `candidate - baseline`.

    Returns mean difference and 95% confidence interval (`ci_low`, `ci_high`). Negative means improvement.
    """
    if not speaker_scores:
        raise ValueError("speaker_scores must be non-empty")
    keys = sorted(speaker_scores.keys())
    base = np.array([speaker_scores[k][0] for k in keys], dtype=np.float64)
    cand = np.array([speaker_scores[k][1] for k in keys], dtype=np.float64)
    diffs = cand - base
    n = len(keys)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "nSpeakers": float(n),
        "baselineMeanWer": round(float(base.mean()), 4),
        "candidateMeanWer": round(float(cand.mean()), 4),
        "meanDiff": round(float(diffs.mean()), 4),
        "ciLow": round(float(ci_low), 4),
        "ciHigh": round(float(ci_high), 4),
    }


def measure_mouth_width_px(outer_lip_points: np.ndarray) -> float:
    """Return horizontal mouth corner distance in native source pixels (landmarks 61 and 291)."""
    if outer_lip_points is None or len(outer_lip_points) < 11:
        return 0.0
    # OUTER_LIP_CONTOUR[0] is landmark 61 (left corner), OUTER_LIP_CONTOUR[10] is landmark 291 (right corner)
    return float(np.linalg.norm(outer_lip_points[0] - outer_lip_points[10]))


def evaluate_pilot_quality(
    mouth_widths_px: list[float],
    tracked_frames: int,
    total_frames: int,
    residual_sync_frames: float | None = None,
) -> dict[str, Any]:
    """Apply provisional v4 source-resolution pilot quality gates (docs/silent-whisper-4.md)."""
    med_mouth = float(np.median(mouth_widths_px)) if mouth_widths_px else 0.0
    track_ratio = float(tracked_frames / max(total_frames, 1))
    sync_ok = residual_sync_frames is None or abs(float(residual_sync_frames)) <= PILOT_MAX_SYNC_ERROR_FRAMES
    mouth_ok = med_mouth >= PILOT_MIN_MOUTH_WIDTH_PX
    track_ok = track_ratio >= PILOT_MIN_TRACKING_RATIO
    reasons: list[str] = []
    if not mouth_ok:
        reasons.append(f"median_mouth_width_px={med_mouth:.1f} < {PILOT_MIN_MOUTH_WIDTH_PX:.0f}")
    if not track_ok:
        reasons.append(f"tracking_ratio={track_ratio:.3f} < {PILOT_MIN_TRACKING_RATIO:.2f}")
    if not sync_ok:
        reasons.append(f"residual_sync_frames={residual_sync_frames:.2f} > {PILOT_MAX_SYNC_ERROR_FRAMES:.1f}")
    return {
        "accepted": bool(mouth_ok and track_ok and sync_ok),
        "medianMouthWidthPx": round(med_mouth, 2),
        "trackingRatio": round(track_ratio, 4),
        "residualSyncFrames": None if residual_sync_frames is None else round(float(residual_sync_frames), 3),
        "reasons": reasons,
    }
