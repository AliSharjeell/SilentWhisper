import numpy as np

from lipreader.beam import candidates
from lipreader.model import decode, greedy
from lipreader.stream import Window

VOCAB = ["<blank>", "<unk>", "▁FAST", "ER", "▁NOW", "<eos>"]


def logits(path):
    scores = np.full((len(path), len(VOCAB)), -20.0)
    scores[np.arange(len(path)), path] = 0.0
    return scores


def test_repeats_blanks_pieces_and_end():
    p = logits([0, 2, 2, 3, 0, 4, 4, 0, 4, 5])
    assert greedy(p, VOCAB) == "faster now now"
    assert [w.frame for w in decode(p, VOCAB)] == [1, 5, 8]


def test_prefix_search_keeps_blank_separated_repeats():
    p = logits([2, 2, 3, 0, 4, 4, 0, 4])
    assert candidates(p, VOCAB)[0][0] == "faster now now"


def test_prefix_search_scores_optional_insertions():
    p = logits([2, 0, 4])
    p[2, [0, 4]] = np.log([0.55, 0.45])
    assert [text for text, _ in candidates(p, VOCAB)] == ["fast", "fast now"]


def test_silence_yields_no_candidate():
    p = logits([0] * 40)
    assert candidates(p, VOCAB) == []
    assert greedy(p, VOCAB) == ""


def test_overlap_uses_word_start_and_never_reranks_partial_windows():
    class FakeReader:
        tokens = VOCAB

        def predict(self, crops):
            return logits([0, 2, 2, 3, 0, 4, 0])

    crops = np.zeros((7, 88, 88))
    left = Window(crops, True, stop=3).recognize(FakeReader(), object())
    right = Window(crops, True, start=3).recognize(FakeReader(), object())
    assert (left.raw, right.raw) == ("faster", "now")
    assert Window(crops, False).recognize(FakeReader(), object()).ranked == "faster now"


def test_draft_uses_lexical_ranker_without_neural_scoring():
    calls = []

    class FakeReader:
        tokens = VOCAB

        def predict(self, crops):
            return logits([0, 2, 2, 3, 0, 4, 0])

    class FakeRanker:
        def read(self, log_probs, tokens, scorer=None):
            calls.append(scorer is not None)
            return "faster now"

    class FakeEnglish:
        ranker = FakeRanker()

        def scores(self, texts):
            raise AssertionError("Drafts must not run neural scoring")

    crops = np.zeros((7, 88, 88))
    assert Window(crops, False).recognize(FakeReader(), FakeEnglish()).ranked == "faster now"
    assert Window(crops, True).recognize(FakeReader(), FakeEnglish()).ranked == "faster now"
    assert Window(crops, True, start=3).recognize(FakeReader(), FakeEnglish()).raw == "now"
    assert calls == [False, True]
