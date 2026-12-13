import json

import numpy as np

from lipreader.ranking import FEATURES, Ranker, alternatives, features
from lipreader.terms import Terms
from lipreader.vocabulary import Vocabulary
from training.data import Clip
from training.lexicon import fit


def test_corpus_model_uses_real_word_boundaries(tmp_path):
    corpus = tmp_path / "dialogue.txt"
    corpus.write_text("[speaker1:] Red car\n[speaker2:] blue train\n" * 6)
    dictionary = tmp_path / "cmudict.txt"
    dictionary.write_text("car K AA1 R\ncar(2) K AA1\ntrains T R EY1 N Z\n")
    output = tmp_path / "demo.npz"
    fit([corpus], dictionary, output)
    v = Vocabulary(output)
    assert v.lookup("speaker") == v.lookup("absent") == 0
    assert v.count[v.lookup("trains")] == 0
    assert v.phones[v.lookup("car")] == 3
    assert len(v.pairs) == 2
    assert len(v.triples) == 0
    assert (
        v.context(0, v.lookup("red"), v.lookup("car"))[1]
        > v.context(0, v.lookup("red"), v.lookup("train"))[1]
    )


def test_real_dictionary_is_bounded_and_handles_unseen_words():
    v = Vocabulary()
    assert len(v.keys) > 120_000
    assert v.lookup("computer") and v.lookup("coffee")
    assert v.lookup("zzzzqwzq") == v.lookup("日本語") == 0
    rows = features(v, [("read my lips", 0), ("read my zzzzqwzq", -2)], 35)
    assert rows.shape == (2, len(FEATURES))
    assert np.isfinite(rows).all()
    assert rows[1, FEATURES.index("missing")] > rows[0, FEATURES.index("missing")]


def test_personal_terms_only_bias_candidates_near_the_visual_leader(tmp_path):
    weights = dict.fromkeys(FEATURES, 0)
    weights["visual"] = 1
    file = tmp_path / "test.json"
    file.write_text(json.dumps({"shortlist": weights, "final": {**weights, "neural": 0.2}}))
    ranker = Ranker(file)
    choices = [("get hub", 0), ("git hub", -0.5)]
    assert ranker.choose(choices, 35) == "get hub"
    ranker.terms = Terms(["GitHub", "Other"])
    assert ranker.choose(choices, 35, lambda ts: np.zeros(len(ts))) == "git hub"
    assert ranker.choose([("get hub", 0), ("git hub", -5)], 35) == "get hub"
    assert ranker.choose([], 20) == ""


def test_no_language_completion_for_silent_video():
    scores = np.full((40, 4), -100)
    scores[:, 0] = 0
    assert not alternatives(scores, ["<blank>", "<unk>", "▁GO", "<eos>"])


def test_holdout_split_is_always_test():
    assert Clip("benchmark/1", "benchmark", np.zeros(1), "example").split == "test"


def test_shipped_ranking_weights_load_and_prefer_valid_english():
    ranker = Ranker()
    assert ranker.shortlist.shape == (len(FEATURES),)
    assert ranker.final.shape == (len(FEATURES) + 1,)
    assert np.isfinite(ranker.shortlist).all() and np.isfinite(ranker.final).all()
    assert ranker.final[-1] > 0
    assert ranker.choose([("i love zzzzqwzq", 0.0), ("i love you", -0.5)], 30) == "i love you"
