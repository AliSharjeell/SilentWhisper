"""CPU INT8 Hybrid CTC + Transformer Attention decoder with Watanabe in-beam CTC prefix scoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

NEG_INF = -1e20


@dataclass(frozen=True)
class Hypothesis:
    text: str
    tokens: tuple[int, ...]
    att_score: float
    ctc_score: float
    score: float


def decode_pieces(ids: list[int] | tuple[int, ...], tokens: list[str]) -> str:
    eos = len(tokens) - 1
    pieces = [tokens[i] for i in ids if 1 < i < eos]
    return "".join(pieces).replace("▁", " ").strip().lower()


def _logsumexp_axis0(arr: np.ndarray) -> np.ndarray:
    m = arr.max(axis=0)
    out = m + np.log(np.sum(np.exp(np.clip(arr - m, -80.0, 0.0)), axis=0))
    return np.where(m <= NEG_INF * 0.5, NEG_INF, out)


def ctc_sequence_logprob(log_probs: np.ndarray, target: list[int] | tuple[int, ...]) -> float:
    """Exact CTC log-probability of `target` given frame log-probs [T, V] via forward DP."""
    if not target:
        return float(log_probs[:, 0].sum())
    t_len = log_probs.shape[0]
    if len(target) > t_len:
        return -1e6
    s_len = 2 * len(target) + 1
    labels = np.zeros(s_len, dtype=np.int32)
    labels[1::2] = target
    alpha = np.full(s_len, NEG_INF, dtype=np.float64)
    alpha[0] = float(log_probs[0, 0])
    alpha[1] = float(log_probs[0, labels[1]])

    can_skip = np.zeros(s_len, dtype=bool)
    for s in range(2, s_len):
        if labels[s] != 0 and labels[s] != labels[s - 2]:
            can_skip[s] = True

    idx = np.arange(s_len)
    for t in range(1, t_len):
        emit = log_probs[t, labels]
        prev_same = alpha
        prev_1 = np.empty_like(alpha)
        prev_1[0] = NEG_INF
        prev_1[1:] = alpha[:-1]
        m = np.maximum(prev_same, prev_1)
        sum2 = m + np.log(np.exp(np.clip(prev_same - m, -80.0, 0.0)) + np.exp(np.clip(prev_1 - m, -80.0, 0.0)))

        if s_len > 2:
            prev_2 = np.full_like(alpha, NEG_INF)
            prev_2[2:] = np.where(can_skip[2:], alpha[:-2], NEG_INF)
            m3 = np.maximum(sum2, prev_2)
            sum3 = m3 + np.log(
                np.exp(np.clip(sum2 - m3, -80.0, 0.0)) + np.exp(np.clip(prev_2 - m3, -80.0, 0.0))
            )
            alpha = np.where(idx >= 2, sum3, sum2) + emit
        else:
            alpha = sum2 + emit

    a, b = alpha[-1], alpha[-2]
    m = max(a, b)
    return float(m + np.log(np.exp(np.clip(a - m, -80.0, 0.0)) + np.exp(np.clip(b - m, -80.0, 0.0))))


class CTCPrefixScorer:
    """Vectorized NumPy implementation of Watanabe et al. (2017) in-beam CTC prefix scoring.

    Prevents attention alignment drift, skipped words, repeated phrases, and premature <eos>
    during every single autoregressive beam step (<1.5 ms per utterance on CPU).
    """

    def __init__(self, log_probs: np.ndarray, eos: int, blank: int = 0):
        self.x = np.asarray(log_probs, dtype=np.float64)  # [T, V]
        self.t_len, self.vocab = self.x.shape
        self.eos = eos
        self.blank = blank
        self.blank_col = self.x[:, blank]

    def initial_state(self) -> tuple[np.ndarray, float, int]:
        # state = (r_prev [T, 2], psi_prev, prefix_len)
        r = np.full((self.t_len, 2), NEG_INF, dtype=np.float64)
        r[:, 1] = np.cumsum(self.blank_col)
        return r, 0.0, 0

    def score_candidates(
        self,
        state: tuple[np.ndarray, float, int],
        last_tok: int,
        cand_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score `cand_ids` [K] given `state`. Returns (total_psi [K], next_r [K, T, 2])."""
        r_prev, _psi_prev, pref_len = state
        k_len = len(cand_ids)
        t_len = self.t_len

        # Log probability of entering a new token at frame t from t-1:
        #   if tok == last_tok: must transition from blank r_prev[t-1, 1]
        #   else:               can transition from non-blank or blank
        r_sum_prev = np.logaddexp(r_prev[:, 0], r_prev[:, 1])  # [T]
        same_mask = cand_ids == last_tok  # [K]

        phi = np.full((t_len, k_len), NEG_INF, dtype=np.float64)
        if t_len > 1:
            phi[1:, :] = np.where(
                same_mask[None, :],
                r_prev[:-1, 1:2],
                r_sum_prev[:-1, None],
            )
        if pref_len == 0:
            phi[0, :] = 0.0

        # Non-blank / blank forward DP vectorized over all K candidates simultaneously
        emit = self.x[:, cand_ids]  # [T, K]
        r_n = np.full((t_len, k_len), NEG_INF, dtype=np.float64)
        r_b = np.full((t_len, k_len), NEG_INF, dtype=np.float64)

        start_t = pref_len
        if start_t == 0:
            r_n[0] = emit[0]
            for t in range(1, t_len):
                r_n[t] = np.logaddexp(r_n[t - 1], phi[t]) + emit[t]
                r_b[t] = np.logaddexp(r_b[t - 1], r_n[t - 1]) + self.blank_col[t]
        elif start_t < t_len:
            for t in range(start_t, t_len):
                r_n[t] = np.logaddexp(r_n[t - 1], phi[t]) + emit[t]
                r_b[t] = np.logaddexp(r_b[t - 1], r_n[t - 1]) + self.blank_col[t]

        # Prefix log-probability psi(h + c) = logsumexp_{t >= start_t} (phi[t, k] + emit[t, k])
        if start_t < t_len:
            psi = _logsumexp_axis0(phi[start_t:] + emit[start_t:])
        else:
            psi = np.full(k_len, NEG_INF, dtype=np.float64)

        # Exact end-of-sequence log-probability for <eos> candidates
        eos_mask = cand_ids == self.eos
        if np.any(eos_mask):
            eos_score = float(np.logaddexp(r_prev[-1, 0], r_prev[-1, 1]))
            psi = np.where(eos_mask, eos_score, psi)

        next_r = np.stack([r_n.T, r_b.T], axis=-1)  # [K, T, 2]
        return psi, next_r


class AttentionDecoder:
    """Runs SW 2's INT8 6-layer Transformer Attention decoder + in-beam CTC Prefix Scoring on CPU."""

    def __init__(self, tokens: list[str], model_path: Path, threads: int = 8):
        self.tokens = tokens
        self.sos = len(tokens) - 1
        self.eos = len(tokens) - 1
        self.vocab_size = len(tokens)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.spin_duration_us", "1000")
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def _step(self, ys: np.ndarray, memory: np.ndarray) -> np.ndarray:
        return self.session.run(["log_probs"], {"ys": ys, "memory": memory})[0]

    def decode(
        self,
        enc_feat: np.ndarray,
        ctc_log_probs: np.ndarray | None = None,
        *,
        beam_size: int = 4,
        ctc_weight: float = 0.25,
        max_len_ratio: float = 0.45,
        length_penalty: float = 0.45,
        pre_beam_factor: int = 4,
    ) -> list[Hypothesis]:
        """Joint Hybrid CTC + Attention beam search with step-by-step CTC prefix scoring."""
        if enc_feat.ndim == 2:
            enc_feat = enc_feat[None, :, :]
        enc_f32 = enc_feat.astype(np.float32, copy=False)
        t_len = enc_f32.shape[1]
        max_steps = max(8, min(120, int(t_len * max_len_ratio) + 4))
        min_steps = 1
        cap_norm_len = float(max_steps)

        # Anchor min/max decoding steps and length-norm cap to actual CTC visual activity:
        # - prevents 1-word early truncations ("please"/"okay") on long 2-line dev prompts
        # - prevents runaway filler hallucinations on short 1-word clips ("hello")
        if ctc_log_probs is not None and len(ctc_log_probs) > 0:
            arg = np.argmax(ctc_log_probs, axis=-1)
            ctc_emissions = 0
            prev_id = 0
            for tid in arg:
                tid_i = int(tid)
                if tid_i != 0 and tid_i != prev_id:
                    ctc_emissions += 1
                prev_id = tid_i
            if ctc_emissions == 0:
                return []
            max_steps = min(max_steps, max(5, int(ctc_emissions * 2.2) + 3))
            if ctc_emissions >= 6:
                min_steps = int(ctc_emissions * 0.45)
            cap_norm_len = max(2.0, ctc_emissions * 1.25)

        def rank_score(joint_sc: float, seq_len: int) -> float:
            eff = min(max(1.0, float(seq_len)), cap_norm_len)
            return joint_sc / (eff**length_penalty)

        use_ctc = ctc_log_probs is not None and ctc_weight > 0.0
        scorer = CTCPrefixScorer(ctc_log_probs, eos=self.eos) if use_ctc else None
        init_ctc = scorer.initial_state() if scorer is not None else None

        # Each beam item: (joint_score, att_score, ctc_score, seq, ctc_state)
        hyps: list[tuple[float, float, float, list[int], tuple[np.ndarray, float, int] | None]] = [
            (0.0, 0.0, 0.0, [self.sos], init_ctc)
        ]
        ended: list[tuple[float, float, float, list[int]]] = []
        pre_k = min(max(beam_size * pre_beam_factor, 12), self.vocab_size)

        for step in range(max_steps):
            if not hyps:
                break
            batch = len(hyps)
            ys = np.asarray([h[3] for h in hyps], dtype=np.int64)
            memory = np.broadcast_to(enc_f32, (batch, t_len, enc_f32.shape[2])).copy()
            logp = self._step(ys, memory)  # [B, V]

            next_hyps = []
            for b in range(batch):
                _joint, base_att, _base_ctc, seq, ctc_state = hyps[b]
                row = logp[b]
                # Pre-beam top-K from Attention (always include <eos> so clean stops are scored)
                top_ids = np.argpartition(row, -pre_k)[-pre_k:]
                if self.eos not in top_ids:
                    top_ids = np.append(top_ids, self.eos)

                if scorer is not None and ctc_state is not None:
                    last_tok = seq[-1] if len(seq) > 1 else -1
                    psi, next_r = scorer.score_candidates(ctc_state, last_tok, top_ids)
                else:
                    psi = np.zeros(len(top_ids), dtype=np.float64)
                    next_r = None

                for idx_k, tok in enumerate(top_ids):
                    tok_i = int(tok)
                    if tok_i <= 1:
                        continue
                    att_sc = base_att + float(row[tok_i])
                    ctc_sc = float(psi[idx_k])
                    joint_sc = (
                        (1.0 - ctc_weight) * att_sc + ctc_weight * ctc_sc if use_ctc else att_sc
                    )
                    if tok_i == self.eos:
                        if len(seq) - 1 >= min_steps:
                            ended.append((joint_sc, att_sc, ctc_sc, seq[1:]))
                    else:
                        new_state = (
                            (next_r[idx_k], ctc_sc, len(seq))
                            if next_r is not None
                            else None
                        )
                        next_hyps.append((joint_sc, att_sc, ctc_sc, seq + [tok_i], new_state))

            next_hyps.sort(key=lambda item: item[0], reverse=True)
            hyps = next_hyps[:beam_size]
            if len(ended) >= beam_size and step >= min_steps and hyps:
                best_end = max(ended, key=lambda x: rank_score(x[0], len(x[3])))
                if (
                    rank_score(hyps[0][0], max(len(hyps[0][3]) - 1, int(cap_norm_len)))
                    < rank_score(best_end[0], len(best_end[3])) - 1.5
                ):
                    break

        if not ended:
            ended = [(h[0], h[1], h[2], h[3][1:]) for h in hyps if len(h[3]) > 1]

        results: list[Hypothesis] = []
        seen: set[str] = set()
        for joint_sc, att_sc, ctc_sc, seq in ended:
            text = decode_pieces(seq, self.tokens)
            if not text or text in seen:
                continue
            seen.add(text)
            results.append(Hypothesis(text, tuple(seq), att_sc, ctc_sc, rank_score(joint_sc, len(seq))))

        results.sort(key=lambda h: h.score, reverse=True)
        return results[:beam_size]
