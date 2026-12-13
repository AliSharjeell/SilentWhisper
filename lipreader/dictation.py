"""One paragraph per shortcut pair, with a replaceable tail."""

from .english import sentence
from .profile import Profile
from .worker import Caption


class Paragraph:
    def __init__(self, profile: Profile):
        self.profile = profile
        self.committed = ""
        self.draft = ""

    def revise(self, caption: Caption) -> str:
        phrase = caption.prediction.text(self.profile)
        text = sentence(" ".join(filter(None, [self.committed, phrase])))
        if caption.final:
            self.committed = text
            self.draft = ""
        else:
            self.draft = text
        return text
