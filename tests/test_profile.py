from pathlib import Path

import pytest

from lipreader.clips import fit
from lipreader.english import errors, normalize, sentence
from lipreader.model import Word
from lipreader.profile import Profile
from lipreader.stream import Prediction


def test_context_required_and_profile_stays_local(tmp_path):
    profile = Profile()
    assert profile.learn("please call rows tonight", "please call rose tonight") == 1
    path = tmp_path / "personal.json"
    profile.save(path)
    loaded = Profile.load(path)
    assert loaded.apply("please call rows tomorrow") == "please call rose tomorrow"
    assert loaded.apply("we need rows of desks") == "we need rows of desks"
    assert loaded.apply("rows") == "rows"


def test_conflicts_and_unrelated_captions_abstain():
    profile = Profile()
    assert not profile.learn("a totally different thing", "someone else")
    profile.learn("my friend lee", "my friend lea")
    profile.learn("my friend lee", "my friend leigh")
    assert profile.apply("my friend lee") == "my friend lee"


def test_more_specific_replacement_wins():
    profile = Profile()
    profile.learn("come over that is fine", "come over it is fine")
    profile.learn("come over that night", "come over at nine")
    assert profile.apply("come over that night") == "come over at nine"


def test_adjacent_confusions_can_share_one_anchor():
    profile = Profile()
    profile.learn("we saw nick and pear", "we saw mick and claire")
    assert profile.apply("then we saw nick and pear") == "then we saw mick and claire"
    assert profile.apply("nick and pear") == "nick and pear"


def test_numeric_and_contracted_forms_are_comparable():
    assert normalize("I'm 24.5") == normalize("I am twenty four point five")
    assert sentence("here i am") == "Here I am"
    assert errors(normalize("a b c"), normalize("a x b c")) == 1
    assert errors(normalize("a b c"), normalize("a x")) == 2


def test_unlabeled_video_cannot_become_training_text():
    with pytest.raises(ValueError, match="reserved"):
        fit([Path("TEST.mp4")], None, Profile())


def test_local_profile_correction_preserves_later_negation():
    """SW 2.1 §5 regression: learning 'get' -> 'git' must never erase 'do not' in ranked text."""
    profile = Profile()
    assert profile.learn("please run get status now", "please run git status now") == 1
    raw_words = [Word(w, i, 0.9) for i, w in enumerate(["please", "run", "get", "status", "now"])]
    pred = Prediction(raw_words, "please run get status now do not push")
    assert pred.text(profile) == "please run git status now do not push"

    # Even when the edit matches raw and ranked has a slight variant, transfer ONLY that span.
    profile2 = Profile()
    assert profile2.learn("please call rows tonight", "please call rose tonight") == 1
    raw_words2 = [Word(w, i, 0.9) for i, w in enumerate(["please", "call", "rows", "tonight"])]
    pred2 = Prediction(raw_words2, "please call roes tonight do not wait")
    assert pred2.text(profile2) == "please call rose tonight do not wait"
