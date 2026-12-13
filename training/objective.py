"""Train a residual calibration network using transcript-level CTC gradients."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from lipreader.adaptation import INPUTS, OUTPUTS, prepare


@dataclass
class Example:
    inputs: torch.Tensor
    basis: torch.Tensor
    logits: torch.Tensor
    mapping: torch.Tensor
    target: torch.Tensor


def example(data, table, target):
    # CTC only needs target symbols, the blank, and the combined probability
    # of all other symbols. This avoids allocating [T, batch, 5049] on CPU.
    ids = data["indices"]
    x, basis, logits = prepare(
        ids, data["scores"], data["blank"], data["mean"], data["contrast"], table
    )
    alphabet, inverse = np.unique(target, return_inverse=True)
    lookup = np.full(len(table), len(alphabet) + 1, dtype=np.int16)
    lookup[alphabet] = np.arange(1, len(alphabet) + 1)
    mapping = np.zeros_like(logits, dtype=np.int16)
    mapping[:, 1:] = lookup[ids]
    return Example(
        torch.from_numpy(x),
        torch.from_numpy(basis.astype(np.float16)),
        torch.from_numpy(logits),
        torch.from_numpy(mapping),
        torch.tensor(inverse + 1).long(),
    )


def network():
    model = nn.Sequential(
        nn.Linear(INPUTS, 24),
        nn.Tanh(),
        nn.Linear(24, OUTPUTS),
        nn.Tanh(),
    )
    nn.init.zeros_(model[2].weight)
    nn.init.zeros_(model[2].bias)
    return model


def batch_loss(model, examples):
    def pad(field):
        return pad_sequence([getattr(row, field) for row in examples])

    lengths = torch.tensor([len(row.logits) for row in examples])
    sizes = torch.tensor([len(row.target) for row in examples])
    targets = torch.cat([row.target for row in examples])
    mapping = pad("mapping").long()
    changes = model(pad("inputs"))
    logits = pad("logits") + (changes.unsqueeze(2) * pad("basis").float()).sum(-1)
    scores = logits.softmax(dim=2)
    merged = torch.zeros(*scores.shape[:2], int(mapping.max()) + 1)
    merged.scatter_add_(2, mapping, scores)
    loss = nn.functional.ctc_loss(
        merged.clamp_min(1e-9).log(),
        targets,
        lengths,
        sizes,
        reduction="mean",
    )
    return loss + 0.015 * changes.square().mean()


def export(model, path, scale=1.0):
    np.savez(
        path,
        w1=model[0].weight.detach().numpy().T,
        b1=model[0].bias.detach().numpy(),
        w2=model[2].weight.detach().numpy().T,
        b2=model[2].bias.detach().numpy(),
        scale=scale,
    )
