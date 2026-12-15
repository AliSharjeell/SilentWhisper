import numpy as np

from lipreader.attention import (
    AttentionDecoder,
    CTCPrefixScorer,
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
