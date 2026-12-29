from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .chunk_teacher import UpdateLinear


@dataclass(frozen=True)
class Geometry:
    width: int = 768
    heads: int = 12
    depth: int = 12
    taps: tuple[int, ...] = (4, 8, 12)
    limit: int = 1500
    rank: int = 8

    def __post_init__(self):
        if (
            min(self.width, self.heads, self.depth, self.rank, self.limit) < 1
            or self.width % self.heads
            or self.limit % 4
            or not self.taps
            or self.taps != tuple(sorted(set(self.taps)))
            or self.taps[0] < 1
            or self.taps[-1] != self.depth
        ):
            raise ValueError("Invalid speech encoder geometry")


@dataclass(frozen=True)
class State:
    owner: object
    frames: int
    mel: Tensor
    hidden: Tensor
    cache: tuple[tuple[Tensor, Tensor], ...]


class Attention(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.heads = shape.heads
        w = shape.width
        self.q_proj = nn.Linear(w, w)
        self.k_proj = nn.Linear(w, w, bias=False)
        self.v_proj = nn.Linear(w, w)
        self.out_proj = nn.Linear(w, w)

    def forward(self, x, mask, past):
        b, t, w = x.shape

        def split(layer):
            return layer(x).reshape(b, t, self.heads, -1).transpose(1, 2)

        q, k, v = split(self.q_proj), split(self.k_proj), split(self.v_proj)
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out_proj(out.transpose(1, 2).reshape(b, t, w)), (k, v)


class Block(nn.Module):
    def __init__(self, shape):
        super().__init__()
        w = shape.width
        self.self_attn = Attention(shape)
        self.self_attn_layer_norm = nn.LayerNorm(w)
        self.fc1 = nn.Linear(w, w * 4)
        self.fc2 = nn.Linear(w * 4, w)
        self.final_layer_norm = nn.LayerNorm(w)

    def forward(self, x, mask, past):
        out, kv = self.self_attn(self.self_attn_layer_norm(x), mask, past)
        x = x + out
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x)))), kv

    def projections(self):
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            yield self.self_attn, name
        yield self, "fc1"
        yield self, "fc2"


class Encoder(nn.Module):
    def __init__(self, shape=Geometry(), *, causal=False):
        super().__init__()
        self.shape = shape
        self.causal = causal
        self._owner = object()
        self.conv1 = nn.Conv1d(80, shape.width, 3, padding=0 if causal else 1)
        self.conv2 = nn.Conv1d(shape.width, shape.width, 3, stride=2, padding=0 if causal else 1)
        self.embed_positions = nn.Embedding(shape.limit, shape.width)
        self.layers = nn.ModuleList(Block(shape) for _ in range(shape.depth))
        self.layer_norm = nn.LayerNorm(shape.width)

    @classmethod
    def from_ssl(cls, state, shape=Geometry()):
        prefix = "model.encoder."
        weights = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        with torch.device("meta"):
            model = cls(shape)
        spec = model.state_dict()
        if weights.keys() != spec.keys() or any(
            not isinstance(t, Tensor)
            or t.shape != spec[k].shape
            or t.dtype != torch.float32
            or t.is_meta
            or not torch.isfinite(t).all()
            for k, t in weights.items()
        ):
            raise ValueError("Unexpected Whisper encoder parameters")
        model.load_state_dict(weights, strict=True, assign=True)
        return model.requires_grad_(False).eval()

    def _start(self, x, state):
        if (
            x.ndim != 3
            or x.size(0) < 1
            or x.size(2) != 80
            or not x.size(1)
            or x.size(1) % 8
            or not x.is_floating_point()
        ):
            raise ValueError("Expected a batch of complete 80 ms log mel blocks")
        frames = 0
        if state is not None:
            g = self.shape
            frames = state.frames
            layout = (len(x), g.heads, frames, g.width // g.heads)
            if (
                state.owner is not self._owner
                or not frames
                or frames < 0
                or frames % 4
                or state.mel.shape != (len(x), 2, 80)
                or state.hidden.shape != (len(x), 1, g.width)
                or state.mel.dtype != x.dtype
                or state.mel.device != x.device
                or state.hidden.dtype != x.dtype
                or state.hidden.device != x.device
                or len(state.cache) != g.depth
                or any(
                    len(pair) != 2
                    or any(
                        u.shape != layout or u.device != x.device or u.dtype != x.dtype
                        for u in pair
                    )
                    for pair in state.cache
                )
            ):
                raise ValueError("Incompatible log mel or attention cache")
        if frames + x.size(1) // 2 > self.shape.limit:
            raise ValueError("Exceeded the absolute position table")
        return frames

    def _encode(self, x, lengths=None, state=None, stream=False):
        offset = self._start(x, state)
        b, n, _ = x.shape
        count = n // 2
        valid = None
        if lengths is not None:
            if (
                lengths.shape != (b,)
                or lengths.dtype != torch.int64
                or lengths.device != x.device
                or lengths.min() < 1
                or lengths.max() * 8 > n
            ):
                raise ValueError("Expected a positive tick count per clip")
            valid = torch.arange(n, device=x.device)[None, :] < lengths[:, None] * 8
            x = x.masked_fill(~valid[..., None], 0)
        if self.causal:
            x = torch.cat((state.mel, x), 1) if state is not None else F.pad(x, (0, 0, 2, 0))
        hidden = F.gelu(self.conv1(x.transpose(1, 2))).transpose(1, 2)
        if valid is not None:
            hidden = hidden.masked_fill(~valid[..., None], 0)
        if self.causal:
            hidden = (
                torch.cat((state.hidden, hidden), 1)
                if state is not None
                else F.pad(hidden, (0, 0, 1, 0))
            )
        y = F.gelu(self.conv2(hidden.transpose(1, 2))).transpose(1, 2)
        end = offset + count
        y = y + self.embed_positions.weight[offset:end]
        mask = None
        if self.causal and count > 4:
            blocks = torch.arange(end, device=x.device) // 4
            mask = blocks[None, :] <= blocks[offset:, None]
        if valid is not None:
            good = valid[:, ::2]
            keys = good[:, None, None, :]
            mask = keys if mask is None else mask & keys
        outputs = []
        cache = []
        for index, layer in enumerate(self.layers):
            y, kv = layer(y, mask, None if state is None else state.cache[index])
            if stream:
                cache.append(kv)
            if index + 1 in self.shape.taps:
                z = self.layer_norm(y) if index + 1 == self.shape.depth else y
                outputs.append(z if valid is None else z.masked_fill(~good[..., None], 0))
        if stream:
            return tuple(outputs), State(
                self._owner, end, x[:, -2:].clone(), hidden[:, -1:].clone(), tuple(cache)
            )
        return tuple(outputs)

    def forward(self, x, lengths=None):
        return self._encode(x, lengths)

    @torch.no_grad()
    def step(self, x, state=None):
        if (
            not self.causal
            or self.training
            or x.dtype != self.conv1.weight.dtype
            or x.device != self.conv1.weight.device
            or torch.is_autocast_enabled(x.device.type)
        ):
            raise ValueError("Expected a causal model and native precision evaluation")
        return self._encode(x, state=state, stream=True)


def convert(teacher: Encoder):
    if teacher.causal or any(p.requires_grad for p in teacher.parameters()):
        raise ValueError("Expected a frozen full-context Whisper encoder")
    with torch.device("meta"):
        model = Encoder(teacher.shape, causal=True)
    model.load_state_dict(teacher.state_dict(), assign=True)
    model.requires_grad_(False)
    for layer in model.layers:
        for obj, name in layer.projections():
            setattr(obj, name, UpdateLinear(getattr(obj, name), teacher.shape.rank))
    return model


@torch.no_grad()
def merge(model: Encoder):
    if not model.causal:
        raise ValueError("Expected a causal adapter")
    for layer in model.layers:
        for obj, name in layer.projections():
            part = getattr(obj, name)
            if not isinstance(part, UpdateLinear):
                raise TypeError("Expected unmerged updates")
            if part.bias is not None:
                merged = part.merged()
            else:
                merged = nn.Linear(
                    part.in_features,
                    part.out_features,
                    bias=False,
                    device=part.weight.device,
                    dtype=part.weight.dtype,
                )
                merged.weight.copy_(part.weight + part.up.weight @ part.down.weight)
            setattr(obj, name, merged)
    model._owner = object()
    return model.requires_grad_(False).eval()
