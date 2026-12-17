"""Rank-eight visual CTC residuals. Training and scoring are restricted to Kaggle."""

import io
import itertools
import json
import re
import tarfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from lipreader.v4_prompts import V4_SESSION_A_PROMPTS, V4_SESSION_B_PROMPTS, V4_SESSION_C_PROMPTS
from training.v4_contracts import audit_split_isolation, content_hash, make_stitch_key

DATA = "alisharjeell/silent-whisper-v4-personal-calib"
MODEL = "alisharjeell/silent-whisper-v4-checkpoints"
SP = (
    "https://raw.githubusercontent.com/mpc001/auto_avsr/"
    "182b62837773ab01052d4ac21ef1d2203ea7d267/spm/unigram/unigram5000.model"
)
PACKS = {"A": V4_SESSION_A_PROMPTS, "B": V4_SESSION_B_PROMPTS, "C": V4_SESSION_C_PROMPTS}


def validate(records, sessions):
    expected = {p["id"]: p for name in sessions for p in PACKS[name]}
    splits = {}
    hashes = set()
    for meta, arr in records:
        prompt = expected.pop(meta["id"], None)
        if not prompt or meta["mode"] != "silent" or not make_stitch_key(meta):
            raise ValueError("Unknown, repeated or non-silent take")
        if any(meta[k] != prompt[k] for k in ("split", "text", "prompt_family")) or meta[
            "calibrationBucket"
        ] != prompt.get("calibrationBucket", 0):
            raise ValueError("Wrong transcript, bucket or split")
        if arr.dtype != np.uint8 or arr.shape[1:] != (88, 88) or not 4 <= len(arr) <= 500:
            raise ValueError("Invalid mouth crops")
        h = content_hash(arr)
        if h != meta["source_hash"] or h in hashes:
            raise ValueError("Duplicate or corrupted clip")
        hashes.add(h)
        splits.setdefault(meta["split"], []).append(meta)
    if expected:
        raise ValueError(f"Missing {len(expected)} required takes")
    ids = [{m["session_id"] for m in rows} for rows in splits.values()]
    if any(len(group) != 1 for group in ids) or len(set.union(*ids)) != len(ids):
        raise ValueError("Sessions must be separate recordings")
    if (
        len({m["speaker_id"] for m, _ in records}) != 1
        or not audit_split_isolation(splits, require_disjoint_speakers=False).ok
    ):
        raise ValueError("Mixed speakers or split leakage")


def load(path, sessions):
    records = []
    with tarfile.open(path, "r:") as archive:
        for name in sorted(archive.getnames()):
            if not name.endswith(".json"):
                continue
            meta = json.load(archive.extractfile(name))
            arr = np.load(
                io.BytesIO(archive.extractfile(name[:-5] + ".npy").read()), allow_pickle=False
            )
            records.append((meta, arr))
    validate(records, sessions)
    return [
        {
            "reference": m["text"],
            "crops": a,
            "split": m["split"],
            "bucket": m["calibrationBucket"],
            "hash": m["source_hash"],
        }
        for m, a in records
    ]


class VisualResidual:
    def __init__(self, reader, weights):
        self.reader = reader
        self.down, self.up = weights

    def __getattr__(self, name):
        return getattr(self.reader, name)

    def predict_features(self, crops):
        enc, base = self.reader.predict_features(crops)
        x = enc[0]
        x = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
        logits = base + 2 * np.tanh(np.tanh(x @ self.down) @ self.up)
        return enc, logits - np.logaddexp.reduce(logits, axis=-1, keepdims=True)


def train(rows, reader, *, smoke=False):
    if not Path("/kaggle/input").is_dir():
        raise RuntimeError("Kaggle only")
    import sentencepiece as spm
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(2)
    torch.manual_seed(41)
    with urlopen(SP, timeout=45) as response:
        sp = spm.SentencePieceProcessor(model_proto=response.read())
    vocab = {s: i for i, s in enumerate(reader.tokens)}
    examples = []
    for row in rows:
        if row["split"] != ("synthetic" if smoke else "v4_session_a") or not row["reference"]:
            raise ValueError("Only A speech is trainable")
        text = " ".join(
            re.findall(r"[A-Z0-9]+(?:'[A-Z]+)?", row["reference"].upper().replace("’", "'"))
        )
        ids = [vocab[p] for p in sp.encode(text, out_type=str)]
        enc, logp = reader.predict_features(row["crops"])
        if (
            not ids
            or min(ids) < 2
            or len(ids) + sum(a == b for a, b in itertools.pairwise(ids)) > len(logp)
        ):
            raise ValueError("Invalid CTC target")
        x = F.layer_norm(torch.from_numpy(enc[0]), (enc.shape[-1],))
        examples.append((x, torch.from_numpy(logp), torch.tensor(ids)))
    down = torch.nn.Parameter(torch.randn(examples[0][0].shape[1], 8) * 0.01)
    up = torch.nn.Parameter(torch.zeros(8, len(reader.tokens)))
    optimizer = torch.optim.AdamW([down, up], lr=0.003)
    # Fixed update budget and seed for each nested training subset.
    for _ in range(2 if smoke else 100):
        optimizer.zero_grad()
        for i in torch.randperm(len(rows))[:4]:
            x, base, ids = examples[int(i)]
            pred = F.log_softmax(base + 2 * torch.tanh(torch.tanh(x @ down) @ up), dim=-1)
            loss = F.ctc_loss(pred[:, None, :], ids, [len(x)], [len(ids)])
            anchor = F.kl_div(pred, base.exp(), reduction="batchmean")
            ((loss + 0.5 * anchor) / 4).backward()
        torch.nn.utils.clip_grad_norm_([down, up], 1.0, error_if_nonfinite=True)
        optimizer.step()
    return down.detach().numpy(), up.detach().numpy()
