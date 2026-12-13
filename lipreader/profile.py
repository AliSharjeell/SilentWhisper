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
        kind, a, b, c, d = edit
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

    def apply(self, raw: str) -> str:
        if not self.examples:
            return raw
        words = normalize(raw)
        result = []
        index = 0
        changed = False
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
                index, replacement = top[0][0]
                result.extend(replacement.split())
                changed = True
            else:
                result.append(words[index])
                index += 1
        return " ".join(result) if changed else raw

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
