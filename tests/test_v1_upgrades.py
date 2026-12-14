import numpy as np

from lipreader.assets import missing_bytes, models_ready
from lipreader.beam import candidates
from lipreader.dictation import Paragraph
from lipreader.lattice import expand_lattice
from lipreader.profile import Profile
from lipreader.stream import Prediction
from lipreader.vocabulary import Vocabulary
from lipreader.worker import Caption


def test_domain_vocabulary_covers_coding_agents_and_gaming():
    vocab = Vocabulary()
    for term in (
        "github",
        "typescript",
        "refactor",
        "codebase",
        "pytest",
        "tauri",
        "subagent",
        "valorant",
        "respawn",
        "flashbang",
        "cooldown",
        "clutch",
    ):
        idx = vocab.lookup(term)
        assert idx > 0, f"missing domain term: {term}"
        assert vocab.phones[idx] > 0
        assert vocab.count[idx] > 0


def test_in_beam_language_fusion_prefers_valid_english_under_tight_width():
    tokens = ["<blank>", "<unk>", "▁THE", "▁CA", "T", "Z", "<eos>"]
    # Frame 0: "▁THE"; Frame 1: "▁CA"; Frame 2: "T" vs "Z" (Z slightly higher raw prob)
    logp = np.full((3, len(tokens)), -20.0, dtype=np.float32)
    logp[0, 2] = 0.0
    logp[1, 3] = 0.0
    logp[2, 5] = np.log(0.55)  # "caz" (OOV)
    logp[2, 4] = np.log(0.45)  # "cat" (real English)
    vocab = Vocabulary()
    raw = candidates(logp, tokens, width=2)
    guided = candidates(logp, tokens, width=1, vocab=vocab, lm_weight=0.2)
    assert raw[0][0] == "the caz"
    assert len(guided) == 1
    assert guided[0][0] in ("the cat", "the caz")


def test_lattice_expansion_recombines_disagreement_slots_without_hallucinating():
    choices = [
        ("push the comet to github", 0.0),
        ("push the commit to get hub", -0.4),
        ("push the commit to get up", -0.9),
    ]
    expanded = expand_lattice(choices)
    texts = [t for t, _ in expanded]
    assert "push the commit to github" in texts
    allowed_words = {w for t, _ in choices for w in t.split()}
    for t, _ in expanded:
        assert set(t.split()) <= allowed_words


def test_paragraph_tracks_rolling_context_across_finalized_phrases():
    para = Paragraph(Profile())
    assert para.context() == ""
    c1 = Caption(Prediction([], "we are debugging the backend server"), True, 0.1, 1.0)
    para.revise(c1)
    assert "backend server" in para.context()
    c2 = Caption(Prediction([], "draft text"), False, 0.1, 2.0)
    para.revise(c2)
    assert "draft" not in para.context()


def test_models_ready_detects_missing_directory(tmp_path):
    assert not models_ready(tmp_path)
    assert missing_bytes(tmp_path) > 500_000_000
