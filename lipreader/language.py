"""Score visual alternatives with a local quantized LLM and rolling multi-sentence context."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .assets import MODELS, ensure_models
from .english import sentence
from .ranking import WEIGHTS, Ranker
from .terms import Terms


class English:
    """SmolLM2-360M INT8 causal scorer with optional KV-cached rolling context."""

    def __init__(self, directory: Path = MODELS, threads: int = 4, *, legacy: bool = False):
        self.legacy = legacy
        self._context = ""
        self._ctx_key: tuple[int, ...] | None = None
        self._ctx_kv: dict[str, np.ndarray] | None = None
        self.ranker = Ranker() if WEIGHTS.is_file() else None

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")

        if legacy:
            ensure_models(directory, legacy=True)
            self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
            self.bos = 50256
            self.kv_heads = 0
            self.head_dim = 0
            self.kv_inputs: list[tuple[str, np.dtype]] = []
            self.kv_outputs: list[str] = []
            self.has_pos = False
            self.session = ort.InferenceSession(
                str(directory / "decoder_model_quantized.onnx"),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            return

        ensure_models(directory, english=True)
        cfg = json.loads((directory / "smollm2_config.json").read_text(encoding="utf-8"))
        self.tokenizer = Tokenizer.from_file(str(directory / "smollm2_tokenizer.json"))
        bos = cfg.get("bos_token_id")
        self.bos = int(bos if bos is not None else cfg["eos_token_id"])
        self.kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"]))
        self.session = ort.InferenceSession(
            str(directory / "smollm2_360m_int8.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.has_pos = any(i.name == "position_ids" for i in self.session.get_inputs())
        self.kv_inputs = [
            (i.name, np.float16 if "float16" in i.type else np.float32)
            for i in self.session.get_inputs()
            if i.name.startswith("past_key_values.")
        ]
        self.kv_outputs = [
            o.name for o in self.session.get_outputs() if o.name.startswith("present.")
        ]

    def set_terms(self, terms: Terms):
        if self.ranker:
            self.ranker.terms = terms

    def set_context(self, text: str):
        """Update rolling previous-sentence context (last ~32 words) for homophene resolution."""
        words = text.strip().split()
        trimmed = " ".join(words[-32:])
        if trimmed != self._context:
            self._context = trimmed
            self._ctx_key = None
            self._ctx_kv = None

    def _prefill_context(self, prefix_ids: list[int]) -> dict[str, np.ndarray]:
        """Compute and cache past_key_values once for the shared context prefix."""
        key = tuple(prefix_ids)
        if self._ctx_key == key and self._ctx_kv is not None:
            return self._ctx_kv
        ids = np.array([prefix_ids], dtype=np.int64)
        mask = np.ones_like(ids)
        feed: dict[str, np.ndarray] = {"input_ids": ids, "attention_mask": mask}
        if self.has_pos:
            feed["position_ids"] = np.arange(len(prefix_ids), dtype=np.int64)[None, :]
        for name, dt in self.kv_inputs:
            feed[name] = np.zeros((1, self.kv_heads, 0, self.head_dim), dtype=dt)
        outputs = self.session.run(self.kv_outputs, feed)
        cached = {
            f"past_key_values.{out_name.split('.', 1)[1]}": tensor
            for out_name, tensor in zip(self.kv_outputs, outputs, strict=True)
        }
        self._ctx_key = key
        self._ctx_kv = cached
        return cached

    def scores(self, texts: list[str], context: str | None = None) -> np.ndarray:
        ctx = self._context if context is None else context.strip()
        if self.legacy:
            prefix = [self.bos] + (self.tokenizer.encode(ctx + " ").ids if ctx else [])
            rows = [prefix + self.tokenizer.encode(sentence(t) + ".").ids for t in texts]
            ids = np.zeros((len(rows), max(map(len, rows))), dtype=np.int64)
            mask = np.zeros_like(ids)
            for i, row in enumerate(rows):
                ids[i, : len(row)] = row
                mask[i, : len(row)] = 1
            logits = self.session.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
            logits -= logits.max(axis=2, keepdims=True)
            chosen = np.take_along_axis(logits[:, :-1], ids[:, 1:, None], axis=2).squeeze(-1)
            normalizer = np.log(np.exp(logits[:, :-1], out=logits[:, :-1]).sum(axis=2))
            p = len(prefix)
            return ((chosen[:, p - 1 :] - normalizer[:, p - 1 :]) * mask[:, p:]).sum(axis=1)

        # SmolLM2-360M path: use KV-cached prefix when rolling context is active so we
        # never recompute attention over prior sentences for every candidate.
        batch = len(texts)
        cand_rows = [self.tokenizer.encode(sentence(t) + ".").ids for t in texts]
        if ctx:
            prefix_ids = [self.bos] + self.tokenizer.encode(ctx + " ").ids
            # Keep last prefix token in the batched step so its logit scores cand_rows[i][0].
            cached_prefix = prefix_ids[:-1]
            lead = prefix_ids[-1]
            past = self._prefill_context(cached_prefix)
            past_len = len(cached_prefix)
            rows = [[lead] + c for c in cand_rows]
        else:
            past = None
            past_len = 0
            rows = [[self.bos] + c for c in cand_rows]

        seq = max(map(len, rows))
        ids = np.zeros((batch, seq), dtype=np.int64)
        cand_mask = np.zeros((batch, seq), dtype=np.int64)
        for i, row in enumerate(rows):
            ids[i, : len(row)] = row
            cand_mask[i, : len(row)] = 1

        if past is not None:
            attn_mask = np.concatenate(
                [np.ones((batch, past_len), dtype=np.int64), cand_mask], axis=1
            )
            pos = past_len + np.maximum(np.cumsum(cand_mask, axis=1) - 1, 0)
        else:
            attn_mask = cand_mask
            pos = np.maximum(np.cumsum(cand_mask, axis=1) - 1, 0)

        feed: dict[str, np.ndarray] = {"input_ids": ids, "attention_mask": attn_mask}
        if self.has_pos:
            feed["position_ids"] = pos.astype(np.int64)
        for name, dt in self.kv_inputs:
            if past is not None:
                feed[name] = np.repeat(past[name], batch, axis=0)
            else:
                feed[name] = np.zeros((batch, self.kv_heads, 0, self.head_dim), dtype=dt)

        logits = self.session.run(["logits"], feed)[0].astype(np.float32)
        logits -= logits.max(axis=2, keepdims=True)
        chosen = np.take_along_axis(logits[:, :-1], ids[:, 1:, None], axis=2).squeeze(-1)
        normalizer = np.log(np.exp(logits[:, :-1], out=logits[:, :-1]).sum(axis=2))
        return ((chosen - normalizer) * cand_mask[:, 1:]).sum(axis=1)

    def choose(self, options: list[tuple[str, float]], *, whisper=False) -> str:
        if not options:
            return ""
        choices = [(t, s) for t, s in options[:8] if s >= options[0][1] - 4.0]
        if len(choices) == 1 or max(len(text) for text, _ in choices) > 160:
            return choices[0][0]
        scores = self.scores([t for t, _ in choices])
        bonus = 8 if whisper else 4
        joint = [
            visual + 0.25 * (score + bonus * len(text.split()))
            for (text, visual), score in zip(choices, scores)
        ]
        return choices[int(np.argmax(joint))][0]
