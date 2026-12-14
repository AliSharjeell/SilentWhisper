"""One paragraph per shortcut pair, with a replaceable tail and rolling context."""

from .english import sentence
from .profile import PROFILE, Profile
from .terms import Terms
from .worker import Caption


class Paragraph:
    def __init__(self, profile: Profile, terms: Terms | None = None):
        self.profile = profile
        self.terms = terms or Terms()
        self.committed = ""
        self.draft = ""
        self.raw = []

    def context(self, max_words: int = 32) -> str:
        """Return the trailing committed words for rolling multi-sentence rescoring."""
        if not self.committed:
            return ""
        words = self.committed.split()
        return " ".join(words[-max_words:])

    def revise(self, caption: Caption) -> str:
        phrase = caption.prediction.text(self.profile)
        text = sentence(" ".join(filter(None, [self.committed, phrase])))
        text = self.terms.spell(text)
        if caption.final:
            if phrase:
                self.raw.append(caption.prediction.raw)
            self.committed = text
            self.draft = ""
        else:
            self.draft = text
        return text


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
