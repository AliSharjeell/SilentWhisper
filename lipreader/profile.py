"""Fit small, local word-confusion tables from corrected English captions."""

import json
from collections import Counter
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path

from .assets import ROOT
from .english import normalize

PROFILE = ROOT / ".local" / "profile.json"


@dataclass(frozen=True)
class Example:
    left: str
    heard: str
    right: str
    intended: str


def spans(source: list[str], target: list[str]):
    """Treat nearby errors with just one shared word as a short phrase."""
    edits = SequenceMatcher(None, source, target, autojunk=False).get_opcodes()
    merged = []
    for edit in edits:
        kind, _, b, _, d = edit
        if kind != "equal" and len(merged) >= 2:
            _, start, _, begin, _ = merged[-2]
            gap, left, right, _, _ = merged[-1]
            if gap == "equal" and right - left == 1 and max(b - start, d - begin) <= 4:
                merged[-2:] = [("replace", start, b, begin, d)]
                continue
        merged.append(edit)
    return merged


class Profile:
    def __init__(self):
        self.examples: Counter[Example] = Counter()

    def learn(self, raw: str, corrected: str) -> int:
        """Learn local substitutions anchored by matching words on either side."""
        source, target = normalize(raw), normalize(corrected)
        edits = spans(source, target)
        added = 0
        for i, (kind, a, b, c, d) in enumerate(edits):
            if kind == "equal" or b - a > 4 or d - c > 4:
                continue
            left = source[max(edits[i - 1][1], a - 2) : a] if i else []
            right = source[b : min(edits[i + 1][2], b + 2)] if i + 1 < len(edits) else []
            if not left and not right:
                continue
            if kind == "insert":
                # Never insert text without a recognized word to replace.
                if left:
                    a, c = a - 1, c - 1
                    left.pop()
                else:
                    b, d = b + 1, d + 1
                    right.pop(0)
            if len(left) + len(right) < (2 if b - a == 1 else 1):
                continue
            example = Example(
                " ".join(left), " ".join(source[a:b]), " ".join(right), " ".join(target[c:d])
            )
            self.examples[example] += 1
            added += 1
        return added

    def _find_local_edits(self, words: list[str]) -> list[tuple[int, int, list[str]]]:
        """Return non-overlapping (start, end, replacement_words) matches in `words`."""
        if not self.examples or not words:
            return []
        edits: list[tuple[int, int, list[str]]] = []
        index = 0
        while index < len(words):
            votes = Counter()
            for example, count in self.examples.items():
                heard = example.heard.split()
                end = index + len(heard)
                if words[index:end] != heard:
                    continue
                left, right = example.left.split(), example.right.split()
                before = words[max(0, index - len(left)) : index]
                after = words[end : end + len(right)]
                matches = (len(left) if before == left else 0) + (
                    len(right) if after == right else 0
                )
                if matches >= (2 if len(heard) == 1 else 1):
                    votes[end, example.intended] += (matches + len(heard)) * count
            top = votes.most_common(2)
            if top and (len(top) == 1 or top[0][1] > top[1][1]):
                end, replacement = top[0][0]
                edits.append((index, end, replacement.split()))
                index = end
            else:
                index += 1
        return edits

    def apply(self, raw: str) -> str:
        if not self.examples:
            return raw
        words = normalize(raw)
        edits = self._find_local_edits(words)
        if not edits:
            return raw
        result: list[str] = []
        cursor = 0
        for start, end, replacement in edits:
            result.extend(words[cursor:start])
            result.extend(replacement)
            cursor = end
        result.extend(words[cursor:])
        return " ".join(result)

    def apply_to_choice(self, ranked: str, raw: str = "") -> str:
        """Apply profile edits locally to `ranked` without ever clobbering unrelated spans.

        First tries direct context-matched edits on `ranked`. If an edit was learned from
        `raw` and does not appear verbatim in `ranked`, transfers only that aligned local
        span when anchored by matching words in `ranked`, leaving the rest of `ranked` intact.
        """
        if not self.examples:
            return ranked
        if not ranked:
            return self.apply(raw) if raw else ranked

        direct = self.apply(ranked)
        if direct != ranked or not raw or raw == ranked:
            return direct

        raw_words = normalize(raw)
        raw_edits = self._find_local_edits(raw_words)
        if not raw_edits:
            return ranked

        ranked_words = normalize(ranked)
        if not ranked_words:
            return ranked

        # Map exact matching token positions from raw_words -> ranked_words.
        matcher = SequenceMatcher(None, raw_words, ranked_words, autojunk=False)
        raw_to_ranked: dict[int, int] = {}
        for block in matcher.get_matching_blocks():
            for offset in range(block.size):
                raw_to_ranked[block.a + offset] = block.b + offset

        negations = frozenset({"no", "not", "never", "dont", "cannot", "cant", "wont", "neither", "nor"})
        out = list(ranked_words)
        # Apply from right to left so earlier spans keep stable indices.
        changed = False
        for a, b, replacement in reversed(raw_edits):
            # Find nearest matched anchor immediately left of `a` and right of `b`.
            left_idx = None
            for i in range(a - 1, max(-1, a - 3), -1):
                if i in raw_to_ranked:
                    left_idx = raw_to_ranked[i] + (a - i)
                    break
            right_idx = None
            for j in range(b, min(len(raw_words), b + 2)):
                if j in raw_to_ranked:
                    right_idx = raw_to_ranked[j] - (j - b)
                    break
            if left_idx is None or right_idx is None:
                continue
            if not (0 <= left_idx < right_idx <= len(out)):
                continue
            # Only replace a bounded, unambiguous span and never erase an unrelated negation.
            span = out[left_idx:right_idx]
            if len(span) > max(4, (b - a) + 1):
                continue
            raw_span = raw_words[a:b]
            if any(w in negations for w in span) and not any(w in negations for w in raw_span):
                continue
            out[left_idx:right_idx] = replacement
            changed = True
        return " ".join(out) if changed else ranked

    def save(self, path: Path = PROFILE):
        path.parent.mkdir(parents=True, exist_ok=True)
        records = [dict(**asdict(key), count=n) for key, n in self.examples.items()]
        temp = path.with_suffix(".part")
        temp.write_text(json.dumps(records, indent=2), encoding="utf-8")
        temp.replace(path)

    @classmethod
    def load(cls, path: Path = PROFILE):
        profile = cls()
        if path.is_file():
            for record in json.loads(path.read_text(encoding="utf-8")):
                count = record.pop("count")
                profile.examples[Example(**record)] = count
        return profile
