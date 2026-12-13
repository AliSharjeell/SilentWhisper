from pathlib import Path

import pytest

from lipreader.clips import fit
from lipreader.english import errors, normalize, sentence
from lipreader.profile import Profile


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
