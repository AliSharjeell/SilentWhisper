"""Fit the small CTC head on local top-k video features, by source split."""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

from lipreader.adaptation import token_features
from lipreader.assets import MODELS, ROOT

from .objective import batch_loss, example, export, network

DATA = ROOT / ".local"


def targets(text, processor, vocabulary):
    cleaned = " ".join(re.findall(r"[A-Z0-9]+(?:'[A-Z]+)?", text.upper().replace("’", "'")))
    return [vocabulary.get(piece, 1) for piece in processor.encode(cleaned, out_type=str)]


def batches(items, size):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def train(folder, output, epochs, whisper_weight):
    torch.set_num_threads(3)
    torch.manual_seed(324)
    rng = random.Random(324)
    tokens = json.loads((MODELS / "tokens.json").read_text(encoding="utf-8"))
    vocab = {piece: i for i, piece in enumerate(tokens)}
    processor = spm.SentencePieceProcessor(model_file=str(DATA / "unigram.model"))
    table = token_features(tokens)
    train_set, dev_set, whispers = [], [], []
    counts, frames = Counter(), Counter()
    groups = set()
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as item:
            split = str(item["split"])
            if split not in {"train", "dev"}:
                continue
            group = str(item["group"])
            target = targets(str(item["label"]), processor, vocab)
            if not target or 1 in target or len(target) >= len(item["blank"]):
                counts["skipped"] += 1
                continue
            sample = example(item, table, target)
            if group.startswith("whisper/") and int(path.stem[:8], 16) % 6 == 0:
                whispers.append(sample)
                domain = "whisper_dev"
            elif split == "dev":
                dev_set.append(sample)
                domain = "dev"
            else:
                groups.add(group)
                domain = "spoken"
                copies = 1
                if group == "heard":
                    copies, domain = 3, "silent"
                elif group.startswith("whisper/"):
                    copies, domain = whisper_weight, "whisper"
                train_set.extend([sample] * copies)
            counts[domain] += 1
            frames[domain] += len(sample.inputs)
    if not dev_set or not train_set or not whispers:
        raise ValueError("Both training and validation groups are required")
    print("Unique clips", dict(counts), "training groups", len(groups), "frames", dict(frames))
    model = network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.01)
    output.mkdir(exist_ok=True, parents=True)
    best = float("inf")
    for epoch in range(epochs + 1):
        losses = []
        if epoch:
            model.train()
            rng.shuffle(train_set)
            for batch in batches(train_set, 24):
                optimizer.zero_grad(set_to_none=True)
                loss = batch_loss(model, batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Training loss diverged")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                losses.append(loss.item())
        model.eval()

        def validate(rows):
            with torch.no_grad():
                return sum(batch_loss(model, b).item() * len(b) for b in batches(rows, 24)) / len(
                    rows
                )

        dev, whisper = validate(dev_set), validate(whispers)
        print(
            f"Epoch {epoch} | train {np.mean(losses) if losses else 0:.5f} | "
            f"spoken {dev:.5f} | whisper {whisper:.5f}",
            flush=True,
        )
        # Select for whispered recognition while retaining a spoken-speech guardrail.
        score = whisper + dev
        if score < best:
            best = score
            export(model, output / "best.npz")
        export(model, output / f"epoch-{epoch}.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DATA / "ctc")
    parser.add_argument("--output", type=Path, default=DATA / "epochs")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--whisper-weight", type=int, default=4)
    args = parser.parse_args()
    train(args.folder, args.output, args.epochs, args.whisper_weight)
