"""CPU INT8 Hybrid CTC + Transformer Attention decoder for Silent Whisper 2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort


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


def ctc_sequence_logprob(log_probs: np.ndarray, target: list[int] | tuple[int, ...]) -> float:
    """Exact CTC log-probability of `target` given frame log-probs [T, V] via forward DP."""
    if not target:
        return float(log_probs[:, 0].sum())
    t_len = log_probs.shape[0]
    if len(target) > t_len:
        return -1e6
    # Expanded blank-interleaved label sequence: [0, y0, 0, y1, ..., 0]
    s_len = 2 * len(target) + 1
    labels = np.zeros(s_len, dtype=np.int32)
    labels[1::2] = target
    neg_inf = -1e30
    alpha = np.full(s_len, neg_inf, dtype=np.float64)
    alpha[0] = float(log_probs[0, 0])
    alpha[1] = float(log_probs[0, labels[1]])

    # Precompute skip-allowed mask: label[s] != 0 and label[s] != label[s-2]
    can_skip = np.zeros(s_len, dtype=bool)
    for s in range(2, s_len):
        if labels[s] != 0 and labels[s] != labels[s - 2]:
            can_skip[s] = True

    idx = np.arange(s_len)
    for t in range(1, t_len):
        emit = log_probs[t, labels]
        prev_same = alpha
        prev_1 = np.empty_like(alpha)
        prev_1[0] = neg_inf
        prev_1[1:] = alpha[:-1]
        m = np.maximum(prev_same, prev_1)
        sum2 = m + np.log(np.exp(prev_same - m) + np.exp(prev_1 - m))

        if s_len > 2:
            prev_2 = np.full_like(alpha, neg_inf)
            prev_2[2:] = np.where(can_skip[2:], alpha[:-2], neg_inf)
            m3 = np.maximum(sum2, prev_2)
            sum3 = m3 + np.log(np.exp(sum2 - m3) + np.exp(prev_2 - m3))
            alpha = np.where(idx >= 2, sum3, sum2) + emit
        else:
            alpha = sum2 + emit

    a, b = alpha[-1], alpha[-2]
    m = max(a, b)
    return float(m + np.log(np.exp(a - m) + np.exp(b - m)))


class AttentionDecoder:
    """Runs SW 2's INT8 6-layer Transformer Attention decoder + exact CTC rescoring on CPU."""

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
        ctc_weight: float = 0.15,
        max_len_ratio: float = 0.45,
        length_penalty: float = 0.65,
    ) -> list[Hypothesis]:
        """Batched Attention beam search with exact Hybrid CTC rescoring."""
        if enc_feat.ndim == 2:
            enc_feat = enc_feat[None, :, :]
        enc_f32 = enc_feat.astype(np.float32, copy=False)
        t_len = enc_f32.shape[1]
        max_steps = max(10, min(80, int(t_len * max_len_ratio) + 8))

        hyps: list[tuple[float, list[int]]] = [(0.0, [self.sos])]
        ended: list[tuple[float, list[int]]] = []
        top_k = min(beam_size + 2, self.vocab_size)

        for _ in range(max_steps):
            if not hyps:
                break
            batch = len(hyps)
            ys = np.asarray([seq for _, seq in hyps], dtype=np.int64)
            memory = np.broadcast_to(enc_f32, (batch, t_len, enc_f32.shape[2])).copy()
            logp = self._step(ys, memory)  # [B, V]

            next_hyps: list[tuple[float, list[int]]] = []
            for b in range(batch):
                base_score, seq = hyps[b]
                row = logp[b]
                cand_ids = np.argpartition(row, -top_k)[-top_k:]
                for tok in cand_ids:
                    tok_i = int(tok)
                    sc = base_score + float(row[tok_i])
                    if tok_i == self.eos:
                        if len(seq) > 1:
                            ended.append((sc, seq[1:]))
                    elif tok_i > 1:
                        next_hyps.append((sc, seq + [tok_i]))

            next_hyps.sort(key=lambda item: item[0], reverse=True)
            hyps = next_hyps[:beam_size]
            if len(ended) >= beam_size and hyps:
                best_ended = max(ended, key=lambda x: x[0] / (max(1, len(x[1])) ** length_penalty))[0]
                if hyps[0][0] < best_ended - 8.0:
                    break

        if not ended:
            ended = [(sc, seq[1:]) for sc, seq in hyps if len(seq) > 1]

        results: list[Hypothesis] = []
        seen: set[str] = set()
        for att_score, seq in ended:
            text = decode_pieces(seq, self.tokens)
            if not text or text in seen:
                continue
            seen.add(text)
            ctc_sc = (
                ctc_sequence_logprob(ctc_log_probs, seq)
                if (ctc_log_probs is not None and ctc_weight > 0.0)
                else 0.0
            )
            norm = max(1, len(seq)) ** length_penalty
            combined = (
                ((1.0 - ctc_weight) * att_score + ctc_weight * ctc_sc) / norm
                if (ctc_log_probs is not None and ctc_weight > 0.0)
                else att_score / norm
            )
            results.append(Hypothesis(text, tuple(seq), att_score, ctc_sc, combined))

        results.sort(key=lambda h: h.score, reverse=True)
        return results
