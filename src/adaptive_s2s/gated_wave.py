from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .chunk_teacher import UpdateLinear, load_adaptation

__all__ = ["GatedContext", "Geometry", "State", "buckets", "convert", "load_adaptation", "merge"]


@dataclass(frozen=True)
class Geometry:
    stem: int = 512
    width: int = 1024
    heads: int = 16
    groups: int = 16
    kernel: int = 128
    buckets: int = 320
    distance: int = 800
    taps: tuple[int, ...] = (4, 8, 12, 16)
    rank: int = 16

    def __post_init__(self):
        axes = (
            self.stem,
            self.width,
            self.heads,
            self.groups,
            self.kernel,
            self.buckets,
            self.distance,
            self.rank,
            *self.taps,
        )
        if (
            not self.taps
            or any(type(v) is not int or v <= 0 for v in axes)
            or self.width % self.heads
            or self.width % self.groups
            or self.kernel % 2
            or self.buckets % 4
            or self.distance <= self.buckets // 4
            or self.taps != tuple(sorted(set(self.taps)))
            or self.rank > self.width
        ):
            raise ValueError("Invalid gated speech geometry")

    @property
    def depth(self):
        return self.taps[-1]


@dataclass(frozen=True)
class State:
    offset: int
    tail: Tensor
    layers: tuple[tuple[Tensor, Tensor], ...]


def buckets(delta: Tensor, shape: Geometry):
    half = shape.buckets // 2
    first = half // 2
    d = delta.abs()
    far = first + torch.log(d.clamp_min(first).float() / first) / math.log(
        shape.distance / first
    ) * (half - first)
    return torch.where(d < first, d, far.long().clamp_max(half - 1)) + (delta > 0).long() * half


class Block(nn.Module):
    projections = ("q", "k", "v", "out", "inner", "outer")

    def __init__(self, shape):
        super().__init__()
        self.shape = shape
        w = shape.width
        self.norm = nn.LayerNorm(w)
        self.ff_norm = nn.LayerNorm(w)
        self.q = nn.Linear(w, w)
        self.k = nn.Linear(w, w)
        self.v = nn.Linear(w, w)
        self.out = nn.Linear(w, w)
        self.gate_scale = nn.Parameter(torch.ones(1, shape.heads, 1, 1))
        self.gate = nn.Linear(w // shape.heads, 8)
        self.inner = nn.Linear(w, w * 4)
        self.outer = nn.Linear(w * 4, w)

    def forward(self, x, relative, mask, cache):
        b, n, d = x.shape

        def heads(t):
            return t.view(b, n, self.shape.heads, -1).transpose(1, 2)

        h = self.norm(x)
        q, k, v = (heads(op(h)) for op in (self.q, self.k, self.v))
        if cache is not None:
            k = torch.cat((cache[0], k), dim=2)
            v = torch.cat((cache[1], v), dim=2)
        gates = self.gate(heads(h)).reshape(b, self.shape.heads, n, 2, 4).sum(-1).sigmoid()
        a, g = gates.chunk(2, -1)
        pos = (a * (g * self.gate_scale - 1) + 2) * relative
        if mask is not None:
            pos = pos.masked_fill(mask, -torch.inf)
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=pos.to(q.dtype))
        x = x + self.out(context.transpose(1, 2).reshape(b, n, d))
        return x + self.outer(F.gelu(self.inner(self.ff_norm(x)))), (k, v)


def weight_of(state, key):
    legacy = (key + ".weight_g", key + ".weight_v")
    modern = tuple(key + ".parametrizations.weight.original" + str(i) for i in (0, 1))
    choices = [pair for pair in (legacy, modern) if all(name in state for name in pair)]
    if len(choices) != 1:
        raise ValueError("Missing or ambiguous positional weights")
    g, v = (state[k] for k in choices[0])
    if g.shape != (1, 1, v.shape[-1]):
        raise ValueError("Mismatched positional normalization")
    return v * (g / torch.linalg.vector_norm(v, dim=(0, 1), keepdim=True))


def layer_names(index):
    prefix = f"encoder.layers.{index}."
    names = {
        "norm": "layer_norm",
        "ff_norm": "final_layer_norm",
        "gate": "attention.gru_rel_pos_linear",
        "inner": "feed_forward.intermediate_dense",
        "outer": "feed_forward.output_dense",
        **{name: "attention." + name + "_proj" for name in ("q", "k", "v", "out")},
    }
    return {
        "gate_scale": prefix + "attention.gru_rel_pos_const",
        **{
            name + "." + p: prefix + dest + "." + p
            for name, dest in names.items()
            for p in ("weight", "bias")
        },
    }


def learnable(key):
    if key.startswith("blocks."):
        return key.split(".")[2] in ("gate", "gate_scale", "norm", "ff_norm")
    return key.startswith(("position.", "bias.", "norm."))


class GatedContext(nn.Module):
    def __init__(self, shape: Geometry, causal=False):
        super().__init__()
        self.shape = shape
        self.causal = causal
        self.norm = nn.LayerNorm(shape.stem)
        self.project = nn.Linear(shape.stem, shape.width)
        k = shape.kernel // 2 + 1 if causal else shape.kernel
        self.position = nn.Conv1d(shape.width, shape.width, k, groups=shape.groups)
        self.bias = nn.Embedding(shape.buckets, shape.heads)
        self.blocks = nn.ModuleList(Block(shape) for _ in range(shape.depth))

    @classmethod
    def from_ssl(cls, state, shape=Geometry()):
        with torch.device("meta"):
            model = cls(shape)
        root = "encoder.pos_conv_embed.conv"
        names = {
            "bias.weight": "encoder.layers.0.attention.rel_attn_embed.weight",
            "position.bias": root + ".bias",
            **{
                a + "." + p: "feature_projection." + b + "." + p
                for a, b in (("norm", "layer_norm"), ("project", "projection"))
                for p in ("weight", "bias")
            },
            **{
                f"blocks.{i}." + a: b for i in range(shape.depth) for a, b in layer_names(i).items()
            },
        }
        if set(names.values()) - state.keys():
            raise ValueError("Incomplete WavLM checkpoint")
        weights = {key: state[name] for key, name in names.items()}
        weights["position.weight"] = weight_of(state, root)
        for key, p in model.state_dict().items():
            value = weights[key]
            if value.shape != p.shape or value.dtype != torch.float32 or not value.isfinite().all():
                raise ValueError(f"Incompatible WavLM weight {key}")
        model.load_state_dict(weights, assign=True)
        return model.requires_grad_(False).eval()

    def _validate(self, x, lengths, state):
        shape = self.shape
        if (
            x.ndim != 3
            or not x.numel()
            or x.shape[-1] != shape.stem
            or x.shape[1] % 4
            or not x.is_floating_point()
        ):
            raise ValueError("Require nonempty complete four-frame groups")
        b, n, _ = x.shape
        if lengths is not None and (
            lengths.shape != (b,)
            or lengths.device != x.device
            or lengths.dtype not in (torch.int32, torch.int64)
            or not ((lengths > 0) & (lengths <= n) & (lengths % 4 == 0)).all()
        ):
            raise ValueError("Invalid frame counts")
        if state is not None:
            head = (b, shape.heads, state.offset, shape.width // shape.heads)
            if (
                state.offset <= 0
                or state.offset % 4
                or state.tail.shape != (b, shape.width, shape.kernel // 2)
                or len(state.layers) != shape.depth
                or any(k.shape != head or v.shape != head for k, v in state.layers)
            ):
                raise ValueError("Incompatible gated speech state")

    def _encode(self, x, lengths=None, state=None, stream=False):
        self._validate(x, lengths, state)
        offset = state.offset if state else 0
        n = x.shape[1]
        keys = torch.arange(n + offset, device=x.device)
        queries = keys[offset:]
        relative = self.bias(buckets(keys[None] - queries[:, None], self.shape)).permute(2, 0, 1)
        h = self.project(self.norm(x))
        mask = None
        valid = None
        if lengths is not None:
            valid = keys[None] < lengths[:, None]
            h = h.masked_fill(~valid[:, :, None], 0)
            mask = ~valid[:, None, None, :]
        if self.causal and not stream:
            future = keys[None] // 4 > queries[:, None] // 4
            mask = future if mask is None else mask | future
        pad = self.shape.kernel // 2
        frame = h.transpose(1, 2)
        window = (
            torch.cat((state.tail, frame), -1)
            if state
            else F.pad(frame, (pad, 0 if self.causal else pad))
        )
        h = h + F.gelu(self.position(window)[..., :n].transpose(1, 2))
        out = []
        cache = []
        for i, block in enumerate(self.blocks):
            h, pair = block(h, relative, mask, state.layers[i] if state else None)
            if stream:
                cache.append(pair)
            if i + 1 in self.shape.taps:
                out.append(h if valid is None else h.masked_fill(~valid[:, :, None], 0))
        if stream:
            return tuple(out), State(offset + n, window[:, :, -pad:].clone(), tuple(cache))
        return tuple(out)

    def forward(self, x, lengths=None):
        return self._encode(x, lengths)

    @torch.inference_mode()
    def step(self, x, state=None):
        if not self.causal or x.ndim != 3 or x.shape[1] != 4:
            raise ValueError("Streaming requires one causal tick")
        return self._encode(x, state=state, stream=True)


def convert(source: GatedContext):
    if source.causal or any(p.requires_grad for p in source.parameters()):
        raise ValueError("Require frozen bidirectional teacher")
    shape = source.shape
    with torch.device("meta"):
        model = GatedContext(shape, causal=True)
    params = source.state_dict()
    params["position.weight"] = params["position.weight"][:, :, : shape.kernel // 2 + 1]
    model.load_state_dict(
        {k: t.clone() if learnable(k) else t for k, t in params.items()}, assign=True
    )
    for name, p in model.named_parameters():
        p.requires_grad_(learnable(name))
    for block in model.blocks:
        for key in block.projections:
            setattr(block, key, UpdateLinear(getattr(block, key), shape.rank))
    return model


def merge(model):
    for block in model.blocks:
        for key in block.projections:
            layer = getattr(block, key)
            if isinstance(layer, UpdateLinear):
                setattr(block, key, layer.merged())
    return model.requires_grad_(False).eval()
