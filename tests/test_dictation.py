from lipreader.dictation import Paragraph
from lipreader.profile import Profile
from lipreader.stream import Prediction
from lipreader.worker import Caption


def test_streaming_one_paragraph_no_duplicate_final():
    transcript = Paragraph(Profile())

    def update(s, final=False):
        return transcript.revise(Caption(Prediction([], s), final, 0, 0))

    assert update("can") == "Can"
    assert update("can we") == "Can we"
    assert update("can we meet", True) == "Can we meet"
    assert update("at home") == "Can we meet at home"
    assert update("at noon", True) == "Can we meet at noon"
    assert update("", True) == "Can we meet at noon"
    assert transcript.committed == "Can we meet at noon"
