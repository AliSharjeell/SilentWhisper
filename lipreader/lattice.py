"""Word-level lattice & confusion-network expansion grounded purely in visual proposals."""

import math
from collections import defaultdict
from difflib import SequenceMatcher


def _align_to_backbone(backbone: list[str], other: list[str]) -> list[tuple[int, str]]:
    """Map words in `other` to slot indices along `backbone` via sequence alignment."""
    matcher = SequenceMatcher(a=backbone, b=other, autojunk=False)
    slots: list[tuple[int, str]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                slots.append((i1 + k, other[j1 + k]))
        elif tag == "replace":
            span_a = i2 - i1
            span_b = j2 - j1
            if span_a == span_b:
                for k in range(span_a):
                    slots.append((i1 + k, other[j1 + k]))
            elif span_a == 1:
                # 1-to-many split (e.g., "github" -> "git hub")
                slots.append((i1, " ".join(other[j1:j2])))
            elif span_b == 1:
                # many-to-1 merge (e.g., "git hub" -> "github")
                slots.append((i1, other[j1]))
                for k in range(1, span_a):
                    slots.append((i1 + k, ""))
            else:
                for k in range(min(span_a, span_b)):
                    slots.append((i1 + k, other[j1 + k]))
        elif tag == "delete":
            for k in range(i2 - i1):
                slots.append((i1 + k, ""))
        # Pure insertions between backbone words are kept only via their original full paths.
    return slots


def expand_lattice(
    choices: list[tuple[str, float]],
    *,
    max_sources: int = 12,
    max_new: int = 16,
    margin: float = 4.5,
) -> list[tuple[str, float]]:
    """Build a word confusion network over top visual hypotheses and synthesize recombinations.

    Only words proposed by the visual decoder can appear in any slot, and each
    synthesized phrase receives a conservative visual score derived from the
    posterior mass of its chosen word alternatives.
    """
    if len(choices) < 2:
        return choices
    leader_text, leader_score = choices[0]
    backbone = leader_text.split()
    if len(backbone) < 3:
        return choices

    pool = [
        (text, score)
        for text, score in choices[:max_sources]
        if score >= leader_score - margin and text.split()
    ]
    if len(pool) < 2:
        return choices

    # Accumulate posterior probability mass per backbone word slot
    total_mass = sum(math.exp(score - leader_score) for _, score in pool)
    slot_mass: list[dict[str, float]] = [defaultdict(float) for _ in backbone]
    for text, score in pool:
        prob = math.exp(score - leader_score) / total_mass
        words = text.split()
        if words == backbone:
            for idx, word in enumerate(backbone):
                slot_mass[idx][word] += prob
        else:
            for idx, token in _align_to_backbone(backbone, words):
                slot_mass[idx][token] += prob

    # Identify disagreement slots where a competing visually proposed token has meaningful mass
    disagreements: list[tuple[int, list[tuple[str, float]]]] = []
    for idx, dist in enumerate(slot_mass):
        if len(dist) < 2:
            continue
        ranked = sorted(dist.items(), key=lambda kv: kv[1], reverse=True)[:3]
        top_p = ranked[0][1]
        alts = [(tok, p) for tok, p in ranked if p >= max(0.08, top_p * 0.12)]
        if len(alts) >= 2:
            # Rank slots by entropy / runner-up strength
            disagreements.append((idx, alts))

    if not disagreements:
        return choices

    # Focus on up to 4 most ambiguous slots to keep recombinations bounded and fast
    disagreements.sort(key=lambda item: item[1][1][1], reverse=True)
    active = disagreements[:4]

    # Beam-combine alternatives across the active disagreement slots
    states: list[tuple[float, dict[int, str]]] = [(0.0, {})]
    for idx, alts in active:
        best_p = max(alts[0][1], 1e-6)
        next_states: list[tuple[float, dict[int, str]]] = []
        for delta, chosen in states:
            for tok, p in alts:
                step_penalty = math.log(max(p, 1e-6) / best_p)
                if delta + step_penalty >= -margin:
                    updated = dict(chosen)
                    updated[idx] = tok
                    next_states.append((delta + step_penalty, updated))
        next_states.sort(key=lambda s: s[0], reverse=True)
        states = next_states[: max_new + len(pool)]

    existing = {text: score for text, score in choices}
    synthesized: list[tuple[str, float]] = []
    for delta, chosen in states:
        words = [chosen.get(i, backbone[i]) for i in range(len(backbone))]
        text = " ".join(part for part in words if part).strip()
        if not text or text in existing:
            continue
        # Slightly conservative visual score so native beam paths win exact ties
        est_score = leader_score + delta - 0.15
        existing[text] = est_score
        synthesized.append((text, est_score))
        if len(synthesized) >= max_new:
            break

    if not synthesized:
        return choices
    merged = list(choices) + synthesized
    merged.sort(key=lambda item: item[1], reverse=True)
    return merged
