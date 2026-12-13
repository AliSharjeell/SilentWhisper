from lipreader.dictation import Paragraph, correct_test, local_profile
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


def test_explicit_whisper_correction_is_separate_from_normal_and_replay(tmp_path):
    path = tmp_path / "profile.json"
    phrase = Paragraph(Profile())
    phrase.raw = ["please call roads tonight"]
    changed = "please call rose tonight"
    for mode in ["replay", "live"]:
        assert not correct_test(mode, True, phrase, changed, path)
    assert not list(tmp_path.iterdir())
    assert correct_test("test", True, phrase, changed, path)
    assert local_profile(True, path).apply(phrase.raw[0]) == changed
    assert local_profile(False, path).apply(phrase.raw[0]) == phrase.raw[0]
    phrase.raw.append("second sentence")
    assert not correct_test("test", False, phrase, changed, path)
