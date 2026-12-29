import math
from functools import lru_cache
from itertools import permutations

import torch
from torch import nn
from torch.nn import functional as F


_INPUT_TYPES = (torch.float16, torch.float32)


def _finite(*tensors):
    if not all(torch.isfinite(t).all() for t in tensors):
        raise ValueError("Nonfinite readout input or parameter")


class ToneReadout(nn.Module):
    def __init__(self, width, rank, size, seed, *, static=False):
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (width, rank, size)):
            raise ValueError("Expected positive width, rank and support size")
        if type(static) is not bool or type(seed) is not int:
            raise ValueError("Expected a boolean static flag and an integer seed")
        self.static = static
        rng = torch.Generator(device="cpu").manual_seed(seed)
        options = {"dtype": torch.float32, "device": "cpu"}
        self.A = nn.Parameter(torch.randn(rank, width, generator=rng, **options) / math.sqrt(width))
        self.b = nn.Parameter(torch.zeros(rank, **options))
        self.G = nn.Parameter(torch.randn(4, rank, generator=rng, **options) / math.sqrt(rank))
        self.B = nn.Parameter(torch.zeros(size, rank, **options))

    def _check(self, hidden):
        if (
            not isinstance(hidden, torch.Tensor)
            or hidden.ndim != 2
            or not hidden.shape[0]
            or hidden.shape[1] != self.A.shape[1]
            or hidden.dtype not in _INPUT_TYPES
            or any(p.device != hidden.device or p.dtype != torch.float32 for p in self.parameters())
        ):
            raise ValueError("Expected aligned hidden rows and FP32 readout parameters")

    def validate(self, hidden):
        self._check(hidden)
        _finite(hidden, *self.parameters())

    def forward(self, hidden):
        self._check(hidden)
        with torch.autocast(hidden.device.type, enabled=False):
            h = torch.ones_like(hidden, dtype=torch.float32) if self.static else hidden.float()
            h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)
            features = torch.tanh(F.linear(h, self.A, self.b))
            codes = self.G - self.G.mean(0)
            return F.linear(features[:, None, :] * codes, self.B)


def _check_logp(delta, base, complement, gold, positions):
    if (
        not isinstance(delta, torch.Tensor)
        or delta.ndim != 3
        or delta.shape[1] != 4
        or delta.dtype != torch.float32
        or not delta.numel()
    ):
        raise ValueError("Expected nonempty FP32 deltas of shape [rows, 4, support]")
    n, _, size = delta.shape
    for tensor, shape, types in (
        (base, (n, size), _INPUT_TYPES),
        (complement, (n,), (torch.float32,)),
        (gold, (n,), (torch.float32,)),
        (positions, (n,), (torch.int64,)),
    ):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device != delta.device
            or tensor.shape != shape
            or tensor.dtype not in types
        ):
            raise ValueError("Expected aligned support, complement, target and index tensors")


def validate_logp(delta, base, complement, gold, positions):
    _check_logp(delta, base, complement, gold, positions)
    _finite(delta, base, complement, gold)
    if torch.any((positions < -1) | (positions >= base.shape[1])):
        raise ValueError("Expected a support index or -1")


def logp(delta, base, complement, gold, positions):
    _check_logp(delta, base, complement, gold, positions)
    relative = base.float() - gold[:, None]
    selected = torch.logsumexp(relative[:, None, :] + delta, dim=-1)
    total = torch.logaddexp(selected, (complement - gold)[:, None])
    outside = positions == -1
    index = positions.masked_fill(outside, 0)[:, None, None].expand(-1, 4, 1)
    correction = delta.gather(-1, index).squeeze(-1)
    return correction.masked_fill(outside[:, None], 0) - total


@lru_cache(maxsize=8)
def _assignments(device):
    with torch.inference_mode(False):
        return torch.tensor(
            [
                [0.25 if j == answer else 0.0 for answer in p for j in range(4)]
                for p in permutations(range(4))
            ],
            dtype=torch.float32,
            device=device,
        )


def _check_scores(scores):
    if (
        not isinstance(scores, torch.Tensor)
        or scores.ndim != 3
        or scores.shape[1:] != (4, 4)
        or not scores.shape[0]
        or scores.dtype != torch.float32
    ):
        raise ValueError("Expected nonempty FP32 scores of shape [batch, 4, 4]")


def validate_scores(scores):
    _check_scores(scores)
    _finite(scores)


def assignment_loss(scores, weight, temperature):
    _check_scores(scores)
    if (
        any(type(x) not in (int, float) or not math.isfinite(x) for x in (weight, temperature))
        or weight < 0
        or temperature <= 0
    ):
        raise ValueError("Expected a nonnegative weight and positive temperature")
    if weight == 0:
        return -scores.diagonal(dim1=1, dim2=2).mean()
    with torch.autocast(scores.device.type, enabled=False):
        means = F.linear(scores.flatten(1), _assignments(scores.device))
    if temperature < torch.finfo(torch.float32).tiny:
        means = means.double()
    identity = means[:, 0]
    best = means.amax(1).detach()
    scaled = (means - best[:, None]) / temperature
    penalty = (best - identity) + temperature * torch.logsumexp(scaled, dim=1)
    return (weight * penalty - identity).mean().float()
