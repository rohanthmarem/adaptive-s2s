from copy import deepcopy
from dataclasses import replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def branch(layer):
    result = deepcopy(layer)
    for output in (result.local, result.project, result.ff[-1]):
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
    return result


def select_blocks(body, train_last, insert_after):
    depth = len(body.layers)
    if not 0 <= train_last <= depth or (train_last and insert_after):
        raise ValueError("Choose expansion or a trainable suffix")
    if list(insert_after) != sorted(set(insert_after)) or any(not 1 <= i <= depth for i in insert_after):
        raise ValueError("Invalid block positions")
    body.requires_grad_(False).eval()
    body.cfg = replace(body.cfg, layers=depth + len(insert_after))
    for i in reversed(insert_after):
        body.layers.insert(i, branch(body.layers[i - 1]))
    optimized = (tuple(i + offset for offset, i in enumerate(insert_after))
                 if insert_after else tuple(range(depth - train_last, depth)))
    for i in optimized:
        body.layers[i].requires_grad_(True)
    return optimized


class PodcastModel(nn.Module):
    def __init__(self, source, train_last=0, insert_after=()):
        super().__init__()
        self.body = deepcopy(source)
        self.optimized = select_blocks(self.body, train_last, insert_after)
        self.body.pool.requires_grad_(True)
        self.regressor = nn.Linear(2 * source.cfg.width, 3)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.body.eval()
        self.body.pool.train(mode)
        for i in self.optimized:
            self.body.layers[i].train(mode)
        return self

    def forward(self, frames, valid):
        h, _ = self.body.encode(frames)
        return self.regressor(self.body.pool(h, valid))


def pair_batches(groups, ticks, batch, span, rng):
    if batch % 2 or min(batch, span) <= 0 or len(groups) != len(ticks):
        raise ValueError("Expected aligned clips and a positive even batch size")
    order = rng.permutation(len(groups))
    ids = order[np.argsort(groups[order], kind="stable")]
    cuts = np.flatnonzero(np.diff(groups[ids])) + 1
    pairs, extra = [], []
    for members in np.split(ids, cuts):
        n = len(members) // 2 * 2
        pairs.append(members[:n].reshape(-1, 2))
        if n < len(members):
            extra.append(members[-1])
    spare = rng.permutation(extra).astype(int)
    pairs.append(spare[:len(spare) // 2 * 2].reshape(-1, 2))
    together = rng.permutation(np.concatenate(pairs))
    width = batch * span // 2
    batches = []
    for start in range(0, len(together), width):
        part = together[start:start + width]
        ordered = part[np.argsort(ticks[part].max(1))].reshape(-1)
        batches.extend(ordered[k:k + batch] for k in range(0, len(ordered), batch))
    if len(spare) % 2:
        if not batches or len(batches[-1]) == batch:
            batches.append(spare[-1:])
        else:
            batches[-1] = np.append(batches[-1], spare[-1])
    tail = batches.pop() if batches and len(batches[-1]) != batch else None
    rng.shuffle(batches)
    yield from batches
    if tail is not None:
        yield tail


def objective(prediction, target, groups, weights):
    p = prediction.float()
    x = p - p.mean(0)
    y = target - target.mean(0)
    denom = x.square().mean(0) + y.square().mean(0) + (p.mean(0) - target.mean(0)).square()
    ccc = (2 * (x * y).mean(0) / denom.clamp_min(1e-7)).mean()
    error = p - target
    same = groups[:-1:2] == groups[1::2]
    change = error[:-1:2] - error[1::2]
    relative = F.smooth_l1_loss(change, torch.zeros_like(change), reduction="none").mean(1)
    gap = (relative * same).sum() / same.sum().clamp_min(1)
    terms = torch.stack((F.smooth_l1_loss(p, target), 1 - ccc, gap))
    loss = weights["smooth_l1"] * terms[0] + weights["concordance"] * terms[1] + weights["within_recording"] * terms[2]
    return loss, terms
