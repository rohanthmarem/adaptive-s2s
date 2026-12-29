import math

import torch
from torch import nn
from torch.nn import functional as F


WIDTH = 1024
CUES = 3
HEADS = 4


def _dense(x):
    return isinstance(x, torch.Tensor) and x.layout == torch.strided and not x.is_meta


def _validate(hidden, lengths, prior, current, cue):
    if (
        not _dense(hidden)
        or hidden.ndim != 3
        or hidden.shape[2] != WIDTH
        or not hidden.numel()
        or hidden.dtype != torch.float16
    ):
        raise ValueError("Expected nonempty frozen FP16 hidden states [batch, time, 1024]")
    batch, time = hidden.shape[:2]
    for tensor, shape, dtype in (
        (lengths, (batch,), torch.long),
        (prior, (batch, time), torch.bool),
        (current, (batch, time), torch.bool),
        (cue, (batch,), torch.long),
    ):
        if (
            not _dense(tensor)
            or tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != hidden.device
        ):
            raise ValueError("Expected aligned lengths, prior/current user masks and cue IDs")
    index = torch.arange(time, device=hidden.device)
    last_prior = torch.where(prior, index, -1).amax(dim=1)
    first_current = torch.where(current, index, time).amin(dim=1)
    last_current = torch.where(current, index, -1).amax(dim=1)
    valid = (
        (last_prior >= 0)
        & (last_prior < first_current)
        & (first_current < time)
        & (last_current < lengths)
        & (lengths <= time)
        & (cue >= 0)
        & (cue < CUES)
    )
    if not valid.all():
        raise ValueError("Expected two ordered nonempty user spans inside each prompt and cue 0–2")


class Grounded(nn.Module):
    def __init__(self, *, seed, pooling="attention"):
        super().__init__()
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("Expected an unsigned 64-bit seed")
        if pooling not in ("attention", "mean"):
            raise ValueError("Expected attention or mean pooling")
        self.pooling = pooling
        rng = torch.Generator(device="cpu").manual_seed(seed)
        options = {"device": "cpu", "dtype": torch.float32}

        def weight(*shape):
            return nn.Parameter(torch.randn(*shape, generator=rng, **options) / math.sqrt(shape[-1]))

        self.prior_query = weight(CUES, HEADS, WIDTH)
        self.prior_value = weight(HEADS, WIDTH)
        self.current_query = weight(2, WIDTH)
        self.current_value = weight(2, WIDTH)
        self.mix = weight(CUES, HEADS)
        self.bias = nn.Parameter(torch.tensor([0.0, 0.0, -1.0], **options))

    def _pool(self, scores, evidence, mask):
        outside = ~mask.unsqueeze(-1)
        if self.pooling == "mean":
            total = evidence.masked_fill(outside, 0).sum(dim=1)
            return total / mask.sum(dim=1, keepdim=True)
        weights = scores.masked_fill(outside, -torch.inf).softmax(dim=1)
        return (weights * evidence).sum(dim=1)

    def forward(self, hidden, lengths, prior, current, cue):
        _validate(hidden, lengths, prior, current, cue)
        if any(p.dtype != torch.float32 or p.device != hidden.device for p in self.parameters()):
            raise ValueError("Expected FP32 reader parameters on the input device")
        with torch.autocast(hidden.device.type, enabled=False):
            states = hidden.detach().float()
            states.masked_fill_(~(prior | current).unsqueeze(-1), 0)
            states.mul_(torch.rsqrt(states.square().mean(dim=-1, keepdim=True) + 1e-6))
            directions = torch.cat((
                self.prior_query.flatten(0, 1), self.prior_value,
                self.current_query, self.current_value,
            ))
            projected = F.linear(states, directions)
            scores, values, latest_scores, latest_values = projected.split(
                (CUES * HEADS, HEADS, 2, 2), dim=-1
            )
            code = cue.clone()
            selected = code[:, None, None, None].expand(-1, states.shape[1], 1, HEADS)
            query = scores.unflatten(-1, (CUES, HEADS)).gather(2, selected).squeeze(2)
            evidence = self._pool(query, values, prior)
            history = (evidence * self.mix[code]).sum(dim=1) + self.bias[0]
            latest = self._pool(latest_scores, latest_values, current) + self.bias[1:]
            action, switch = latest.unbind(dim=1)
            logits = torch.lerp(history, action, switch.sigmoid())
            if not (
                torch.isfinite(projected).all()
                & torch.isfinite(self.mix).all()
                & torch.isfinite(self.bias).all()
                & torch.isfinite(logits).all()
            ):
                raise ValueError("Nonfinite user states or action reader")
            return logits

    def export(self):
        return {k: v.detach().to("cpu", copy=True) for k, v in self.state_dict().items()}

    @classmethod
    def restore(cls, state, *, pooling="attention"):
        reader = cls(seed=0, pooling=pooling)
        expected = reader.state_dict()
        if not isinstance(state, dict) or state.keys() != expected.keys() or any(
            not _dense(value)
            or value.shape != expected[name].shape
            or value.dtype != torch.float32
            or not value.isfinite().all()
            for name, value in state.items()
        ):
            raise ValueError("Invalid grounded reader state")
        reader.load_state_dict(state, strict=True)
        return reader
