import numpy as np

from lipreader.attention import (
    AttentionDecoder,
    CTCPrefixScorer,
    align_tokens_to_ctc,
    ctc_sequence_logprob,
    decode_pieces,
)


def test_ctc_prefix_scorer_matches_exact_full_dp_including_repeats():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(12, 6)).astype(np.float64)
    log_probs = raw - np.log(np.exp(raw).sum(axis=-1, keepdims=True))
    scorer = CTCPrefixScorer(log_probs, eos=5)

    for seq in ([2, 3], [2, 2, 3], [4, 2, 2, 4]):
        state = scorer.initial_state()
        last = -1
        for tok in seq:
            psi, next_r = scorer.score_candidates(state, last, np.array([tok]))
            state = (next_r[0], float(psi[0]), state[2] + 1)
            last = tok
        eos_psi, _ = scorer.score_candidates(state, last, np.array([5]))
        exact = ctc_sequence_logprob(log_probs, seq)
        assert abs(float(eos_psi[0]) - exact) < 1e-5


def test_ctc_sequence_logprob_exact_match_beats_mismatch():
    # Vocab: 0=blank, 1=<unk>, 2=▁hello, 3=▁world, 4=<eos>
    log_probs = np.full((6, 5), -8.0, dtype=np.float32)
    for t, tok in enumerate([0, 2, 2, 0, 3, 0]):
        log_probs[t, tok] = -0.05
    good = ctc_sequence_logprob(log_probs, [2, 3])
    bad = ctc_sequence_logprob(log_probs, [3, 2])
    assert good > bad + 5.0


def test_attention_decoder_beam_search_and_ctc_rescore():
    tokens = ["<blank>", "<unk>", "▁hello", "▁world", "▁word", "<eos>"]
    dec = object.__new__(AttentionDecoder)
    dec.tokens = tokens
    dec.sos = 5
    dec.eos = 5
    dec.vocab_size = 6

    def fake_step(ys, memory):
        out = np.full((len(ys), 6), -10.0, dtype=np.float32)
        for i, seq in enumerate(ys):
            if len(seq) == 1:
                out[i, 2] = -0.1  # ▁hello
            elif len(seq) == 2:
                out[i, 3] = -0.6  # ▁world (slightly lower attn)
                out[i, 4] = -0.5  # ▁word  (slightly higher attn)
            else:
                out[i, 5] = -0.05  # <eos>
        return out

    dec._step = fake_step
    enc = np.zeros((1, 8, 768), dtype=np.float32)
    # CTC strongly favors ▁world (3) over ▁word (4)
    ctc = np.full((8, 6), -8.0, dtype=np.float32)
    for t, tok in enumerate([0, 2, 2, 0, 3, 3, 0, 0]):
        ctc[t, tok] = -0.05

    hyps = dec.decode(enc, ctc, beam_size=3, ctc_weight=0.25)
    assert hyps[0].text == "hello world"
    assert decode_pieces(hyps[0].tokens, tokens) == "hello world"

    # SW 2.1: score_sequence must give identical evidence for identical token sequences.
    scored = dec.score_sequence(enc, ctc, hyps[0].tokens, ctc_weight=0.25)
    assert scored is not None
    assert scored.text == hyps[0].text
    assert abs(scored.att_score - hyps[0].att_score) < 1e-5
    assert abs(scored.ctc_score - hyps[0].ctc_score) < 1e-5
    assert abs(scored.score - hyps[0].score) < 1e-5


def test_align_tokens_to_ctc_monotonic_and_adjacent_repeat_blank_rule():
    # Vocab: 0=<blank>, 1=<unk>, 2=▁very, 3=▁git, 4=hub, 5=<eos>
    tokens = ["<blank>", "<unk>", "▁very", "▁git", "hub", "<eos>"]
    lp = np.full((10, 6), -8.0, dtype=np.float32)
    # Frames: 0=blank, 1=▁very, 2=blank, 3=▁very, 4=blank, 5=▁git, 6=hub, 7..9=blank
    for t, tok in enumerate([0, 2, 0, 2, 0, 3, 4, 0, 0, 0]):
        lp[t, tok] = -0.05

    res = align_tokens_to_ctc(lp, [2, 2, 3, 4], tokens)
    assert res.ok
    assert [w.text for w in res.words] == ["very", "very", "github"]
    # First piece frame marks each word; adjacent identical tokens strictly separated by blank.
    assert res.words[0].start_frame == 1
    assert res.words[1].start_frame == 3
    assert res.words[2].start_frame == 5 and res.words[2].end_frame == 7

    # Impossible when too few frames for adjacent identical tokens (needs at least 3 frames for [2, 2]).
    short_lp = np.full((2, 6), -1.0, dtype=np.float32)
    bad = align_tokens_to_ctc(short_lp, [2, 2], tokens)
    assert not bad.ok and bad.reason == "too_few_frames"
