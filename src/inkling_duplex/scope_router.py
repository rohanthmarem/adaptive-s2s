import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


WIDTH = 1024
HEADS = 4


class Reading(NamedTuple):
    margin: torch.Tensor
    scores: torch.Tensor
    values: torch.Tensor
    priority: torch.Tensor

    def interventions(self):
        weights = self.scores.softmax(dim=1)
        first = self.scores.argsort(dim=1, descending=True, stable=True)[:, :2]
        switched = weights.scatter(1, first, weights.gather(1, first.flip(1)))
        valid = self.scores.isfinite()
        return {
            "swap_values": (switched * self.values).sum(1),
            "uniform": (valid * self.values).sum(1) / valid.sum(1),
            "drop_query": (self.priority.softmax(dim=1) * self.values).sum(1),
        }


def _check(memory, valid, query, similarity, cue):
    if (
        type(memory) is not torch.Tensor or memory.ndim != 4 or not memory.numel()
        or memory.shape[-1] != WIDTH or memory.dtype != torch.float16
        or type(query) is not torch.Tensor or query.ndim != 3 or not query.numel()
    ):
        raise ValueError("Expected frozen sentence and request representations")
    n, slots, length, _ = memory.shape
    inputs = (
        (valid, (n, slots, length), torch.bool),
        (query, (n, query.shape[1], WIDTH), torch.float16),
        (similarity, (n, query.shape[1], slots), torch.float32),
        (cue, (n,), torch.int64),
    )
    if memory.layout != torch.strided or any(
        type(x) is not torch.Tensor or x.layout != torch.strided or x.shape != shape
        or x.device != memory.device or x.dtype != dtype for x, shape, dtype in inputs
    ):
        raise ValueError("Unaligned sentence routing features")
    if not ((valid.any(2).sum(1) >= 2) & (cue >= 0) & (cue <= 2)).all():
        raise ValueError("Expected two or more sentences and observed cue codes 0, 1 or 2")


def _normalize(x):
    y = x.detach().float()
    return y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)


class ScopeRouter(nn.Module):
    def __init__(self, *, seed):
        super().__init__()
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("Expected an unsigned seed")
        gen = torch.Generator(device="cpu").manual_seed(seed)
        options = {"device": "cpu", "dtype": torch.float32}

        def weight(*shape):
            return nn.Parameter(torch.randn(*shape, generator=gen, **options) / math.sqrt(shape[-1]))

        self.directions = weight(2 * HEADS + 1, WIDTH)
        self.evidence = weight(HEADS + 1, WIDTH)
        self.mix = weight(2, HEADS)
        self.bias = nn.Parameter(torch.zeros((), **options))
        self.salience = nn.Parameter(torch.zeros(WIDTH, **options))
        self.gain = nn.Parameter(torch.tensor(math.log(math.expm1(3.0)), **options))

    def forward(self, memory, valid, query, similarity, cue, *, use_query=True):
        _check(memory, valid, query, similarity, cue)
        if type(use_query) is not bool or any(
            p.dtype != torch.float32 or p.device != memory.device for p in self.parameters()
        ):
            raise ValueError("Expected a boolean query switch and FP32 router")
        with torch.autocast(memory.device.type, enabled=False):
            present = valid.any(2)
            code = torch.where(cue == 2, 0, cue)
            states = _normalize(memory)
            projected = F.linear(states, torch.cat((self.directions, self.evidence)))
            both, common, evidence = projected.split((2 * HEADS, 1, HEADS + 1), dim=-1)
            ix = code[:, None, None, None, None].expand(-1, *both.shape[1:3], 1, HEADS)
            selected = both.unflatten(-1, (2, HEADS)).gather(3, ix).squeeze(3)
            logits = torch.cat((selected, common), dim=-1)
            masked = logits.masked_fill(~valid.unsqueeze(-1), -torch.inf)
            masked = masked.masked_fill(~present[:, :, None, None], 0)
            pooled = (masked.softmax(dim=2) * evidence).sum(dim=2)
            values = (pooled[..., :HEADS] * self.mix[code, None]).sum(-1) + self.bias
            raw = pooled[..., HEADS]
            salience = 2 * torch.sigmoid(F.linear(_normalize(query), self.salience[None]))
            match = (salience * similarity.detach()).sum(dim=1) * F.softplus(self.gain)
            score = raw + float(use_query) * match
            priority = raw.masked_fill(~present, -torch.inf)
            scores = score.masked_fill(~present, -torch.inf)
            margin = (scores.softmax(dim=1) * values).sum(1)
            if not (
                score.isfinite().all() & values.isfinite().all() & margin.isfinite().all()
                & projected.isfinite().all()
            ):
                raise FloatingPointError("Invalid sentence routing score")
            return Reading(margin, scores, values, priority)

    def export(self):
        return {k: v.detach().to("cpu", copy=True) for k, v in self.state_dict().items()}

    @classmethod
    def restore(cls, state, device):
        reader = cls(seed=0)
        expected = reader.state_dict()
        if type(state) is not dict or state.keys() != expected.keys() or any(
            type(x) is not torch.Tensor or x.device.type != "cpu" or x.requires_grad
            or x.layout != torch.strided or x.dtype != torch.float32
            or x.shape != expected[k].shape or not x.isfinite().all()
            for k, x in state.items()
        ):
            raise ValueError("Invalid router checkpoint")
        reader.load_state_dict(state, strict=True)
        reader.to(device).requires_grad_(False).eval()
        if any(not torch.equal(x, state[k]) for k, x in reader.export().items()):
            raise ValueError("Router changed after reload")
        return reader
