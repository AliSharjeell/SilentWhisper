"""Small optional dictionary of local names and preferred English spellings."""

import re

_VALID = re.compile(r"[a-zA-Z][a-zA-Z0-9' -]{1,47}")


class Terms:
    def __init__(self, entries=()):
        self.names = {}
        for term in entries[:256]:
            display = " ".join(term.split())
            if _VALID.fullmatch(display) and len(display.split()) <= 4:
                self.names[display.replace(" ", "").lower()] = display

    def _matches(self, text):
        # A user's compound may be emitted as separate words ("git hub").
        # Only combine existing letters and require whole word boundaries.
        words = text.split()
        i = 0
        while i < len(words):
            for end in range(min(i + 4, len(words)), i, -1):
                key = "".join(words[i:end]).lower()
                if key in self.names:
                    yield self.names[key], True
                    i = end
                    break
            else:
                yield words[i], False
                i += 1

    def bonus(self, text):
        if not self.names:
            return 0.0
        hits = {word for word, match in self._matches(text) if match}
        return min(len(hits), 2) * 1.25

    def spell(self, text):
        if not self.names:
            return text
        return " ".join(word for word, _ in self._matches(text))
