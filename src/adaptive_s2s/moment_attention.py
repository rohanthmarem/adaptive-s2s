from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from adaptive_s2s.speaker_views import SpeakerViews


class TickBatch(NamedTuple):
    values: torch.Tensor
    row: torch.Tensor
    time: torch.Tensor
    permuted: torch.Tensor
    count: int


class MomentBank:
    def __init__(self, x, lengths, seed):
        if (
            lengths.dtype.kind not in "iu"
            or lengths.ndim != 1
            or not len(lengths)
            or lengths.min() < 1
            or lengths.max() > 256
            or x.shape != (int(lengths.sum()), 192)
            or x.dtype != np.float16
            or not np.isfinite(x).all()
        ):
            raise ValueError("Incomplete chronological speech features")
        self.x = torch.from_numpy(x).float()
        self.lengths = torch.from_numpy(lengths.astype(np.int64))
        self.start = self.lengths.cumsum(0) - self.lengths
        rng = np.random.default_rng(seed)
        pieces = [
            np.linspace(-1, 1, int(n), dtype=np.float32)
            if n > 1
            else np.zeros(1, np.float32)
            for n in lengths
        ]
        self.time = torch.from_numpy(np.concatenate(pieces))[:, None]
        self.permuted = torch.from_numpy(
            np.concatenate([rng.permutation(x) for x in pieces])
        )[:, None]

    def batch(self, indices):
        if (
            indices.dtype != torch.long
            or indices.ndim != 1
            or not len(indices)
            or indices.min() < 0
            or indices.max() >= len(self.lengths)
        ):
            raise ValueError("Unknown or empty utterance batch")
        n = self.lengths[indices]
        row = torch.arange(len(n)).repeat_interleave(n)
        offsets = self.start[indices] - (n.cumsum(0) - n)
        idx = offsets[row] + torch.arange(len(row))
        return TickBatch(
            self.x.index_select(0, idx), row, self.time[idx], self.permuted[idx], len(n)
        )


def coefficients(logits, row, count):
    if (
        row.ndim != 1
        or row.dtype != torch.long
        or count <= 0
        or logits.shape != (len(row), 4)
        or not logits.is_floating_point()
        or not torch.isfinite(logits).all()
        or not len(row)
        or row.min() < 0
        or row.max() >= count
        or (torch.bincount(row, minlength=count) == 0).any()
    ):
        raise ValueError("Invalid tick scores or absent turn")
    group_max = logits.new_full((count, 4), -torch.inf)
    group_max.scatter_reduce_(
        0, row[:, None].expand_as(logits), logits.detach(), "amax"
    )
    scores = torch.exp(logits - group_max[row])
    totals = logits.new_zeros(count, 4).index_add_(0, row, scores)
    return scores / totals[row]


def moments(values, row, weights, count):
    def weighted(flat):
        x = (flat.reshape(-1, 48, 4) * weights[:, None]).flatten(1)
        return values.new_zeros(count, 192).index_add_(0, row, x)

    mean = weighted(values)
    variance = weighted((values - mean.index_select(0, row)).square())
    return mean, (variance + 1e-5).sqrt()


class MomentReader(SpeakerViews):
    count = 6

    def __init__(self, arm, hidden, fusion, dropout, view_dropout):
        if arm not in ("uniform", "ordered", "content", "permuted"):
            raise ValueError("Unregistered time coordinates")
        super().__init__(192, hidden, fusion, dropout, view_dropout)
        self.arm = arm
        self.attention = nn.Sequential(nn.Linear(194, 64), nn.Tanh(), nn.Linear(64, 4))

    def pool(self, batch):
        values, row, t, randomized, count = batch
        if self.arm == "uniform":
            logits = values.new_zeros(len(values), 4)
        else:
            if self.arm == "content":
                t = torch.zeros_like(t)
            elif self.arm == "permuted":
                t = randomized
            logits = self.attention(torch.cat([values, t, t.square()], 1))
        return moments(values, row, coefficients(logits, row, count), count)

    def forward(self, current, reference, stats):
        mean, spread = stats
        if mean.shape != (len(current), 192) or spread.shape != mean.shape:
            raise ValueError("Moment count does not match the current turns")
        return super().forward(
            torch.cat([current, mean], 1), torch.cat([reference, mean - spread], 1)
        )

    @torch.inference_mode()
    def bind(self, bank, indices, current, size):
        if (
            self.training
            or len(indices) != len(current)
            or not len(indices)
            or size < 1
        ):
            raise ValueError("Expected an aligned inference panel")
        pairs = [self.pool(bank.batch(idx)) for idx in indices.split(size)]
        stats = tuple(torch.cat(items) for items in zip(*pairs, strict=True))
        return Panel(self, current, stats).eval()


class Panel(nn.Module):
    def __init__(self, model, current, stats):
        super().__init__()
        self.model = model
        self.current = current.clone()
        self.stats = stats

    @torch.inference_mode()
    def forward(self, current, reference):
        if (
            self.training
            or self.model.training
            or not torch.equal(current, self.current)
        ):
            raise ValueError("Only speaker memory may vary during panel evaluation")
        return self.model(current, reference, self.stats)
