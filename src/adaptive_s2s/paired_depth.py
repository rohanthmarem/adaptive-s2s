from copy import deepcopy
from dataclasses import replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def deepen(parent: nn.Module) -> nn.Module:
    child = deepcopy(parent)
    child.cfg = replace(parent.cfg, layers=2 * len(parent.layers))
    blocks = []
    for original in child.layers:
        extra = deepcopy(original)
        for output in (extra.local, extra.project, extra.ff[-1]):
            output.weight.zero_()
            output.bias.zero_()
        blocks.extend((original, extra))
    child.layers = nn.ModuleList(blocks)
    return child.train(parent.training)


def ranking(scores: torch.Tensor, votes: torch.Tensor, widths: torch.Tensor) -> torch.Tensor:
    n = len(scores)
    if (
        n == 0
        or n % 2
        or scores.shape != (n, 8)
        or votes.shape != scores.shape
        or widths.shape != (n,)
    ):
        raise ValueError(
            "Expected adjacent pairs with eight scores, rating probabilities and a vocabulary size per recording"
        )
    neutral = torch.where(widths == 7, torch.logaddexp(scores[:, 4], scores[:, 6]), scores[:, 4])
    observed = torch.cat((scores[:, :4], neutral[:, None], scores[:, 5:]), dim=1)
    advantage = observed[::2] - observed[1::2]
    cost = F.softplus(advantage[:, None, :] - advantage[:, :, None])
    return (votes[::2, :, None] * votes[1::2, None, :] * cost).sum((1, 2))


def arrange(groups: np.ndarray, codes: np.ndarray, train: np.ndarray, seed: int, epoch: int):
    if (
        any(x.ndim != 1 or x.dtype.kind not in "iu" for x in (groups, codes, train))
        or groups.shape != codes.shape
    ):
        raise ValueError("Expected aligned integral group and category codes, and training indices")
    if (
        not len(train)
        or len(train) % 2
        or not np.array_equal(np.flatnonzero(groups >= 0), np.sort(train))
        or np.any(groups[groups < 0] != -1)
        or set(codes[train]) != {6, 7, 8}
    ):
        raise ValueError(
            "Only training rows may have group labels, and all three corpora are required"
        )
    rng = np.random.default_rng([seed, epoch, 7301])
    scrambled = rng.permutation(train)
    ordered = scrambled[np.argsort(groups[scrambled], kind="stable")]
    together = groups[ordered[1:]] == groups[ordered[:-1]]
    if np.any(together & (codes[ordered[1:]] != codes[ordered[:-1]])):
        raise ValueError("Group spans multiple corpora")
    start = np.maximum.accumulate(np.where(np.r_[True, ~together], np.arange(len(ordered)), 0))
    first = np.flatnonzero(together & ((np.arange(len(ordered)) - start)[:-1] % 2 == 0))
    singles = np.ones(len(ordered), dtype=bool)
    singles[first] = False
    singles[first + 1] = False
    pairs = np.stack((ordered[first], ordered[first + 1]), axis=1)
    remaining = rng.permutation(ordered[singles]).reshape(-1, 2)
    mixed = rng.permutation(np.concatenate((pairs, remaining)))
    match = groups[mixed[:, 0]] == groups[mixed[:, 1]]
    paired_codes = codes[mixed[match, 0]]
    if set(paired_codes) != {6, 7, 8}:
        raise ValueError("Every corpus needs at least one matched pair")
    freq = np.bincount(paired_codes.astype(np.int64))
    weight = np.zeros(len(mixed), dtype=np.float32)
    weight[match] = len(mixed) / (3 * freq[paired_codes])
    return mixed.reshape(-1), weight
