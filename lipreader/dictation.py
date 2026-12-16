"""One paragraph per shortcut pair, with a committed prefix, replaceable tail, and rolling context."""

from .english import sentence
from .profile import PROFILE, Profile
from .terms import Terms
from .worker import Caption


def _format_tail(phrase: str, *, is_start: bool) -> str:
    """Format only the newly editable phrase without touching previously committed text."""
    text = " ".join(phrase.split())
    if not text:
        return ""
    if is_start:
        return sentence(text)
    words = text.split()
    formatted = [
        "I" if w == "i" else ("I'" + w[2:] if w.startswith("i'") else w)
        for w in words
    ]
    return " ".join(formatted)


class Paragraph:
    def __init__(self, profile: Profile, terms: Terms | None = None):
        self.profile = profile
        self.terms = terms or Terms()
        self.committed = ""
        self.tentative = ""
        self.draft = ""
        self.raw = []

    def context(self, max_words: int = 32) -> str:
        """Return only the stable committed prefix for rolling multi-sentence rescoring."""
        if not self.committed:
            return ""
        words = self.committed.split()
        return " ".join(words[-max_words:])

    def _compose(self, committed: str, tail: str) -> str:
        if committed and tail:
            return f"{committed} {tail}"
        return committed or tail

    def revise(self, caption: Caption) -> str:
        phrase = caption.prediction.text(self.profile)
        tentative = getattr(caption.prediction, "tentative", "")
        if phrase:
            phrase = _format_tail(self.terms.spell(phrase), is_start=not self.committed)
        if tentative:
            tentative = _format_tail(
                self.terms.spell(tentative), is_start=not (self.committed or phrase)
            )

        if caption.final:
            if phrase:
                self.raw.append(caption.prediction.raw)
                self.committed = self._compose(self.committed, phrase)
            self.tentative = tentative
            self.draft = ""
            return self._compose(self.committed, self.tentative)

        combined_tail = self._compose(phrase, tentative)
        self.draft = self._compose(self.committed, combined_tail)
        return self.draft


def local_profile(whisper: bool, path=PROFILE):
    profile = Profile.load(path)
    if whisper:
        additions = Profile.load(path.with_name("whisper-profile.json"))
        profile.examples.update(additions.examples)
    return profile


def correct_test(mode: str, whisper: bool, paragraph: Paragraph, text: str, path=PROFILE):
    """An explicit correction to a single camera test. Never learn a replay."""
    if mode != "test" or len(paragraph.raw) != 1 or not 0 < len(text.strip()) <= 300:
        return False
    if whisper:
        path = path.with_name("whisper-profile.json")
    profile = Profile.load(path)
    if not profile.learn(paragraph.raw[0], text):
        return False
    profile.save(path)
    return True
