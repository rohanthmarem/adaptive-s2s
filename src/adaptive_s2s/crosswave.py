from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import crosswave_weights as weights
from .chunk_acoustics import WaveContext, WaveState
from .chunk_teacher import UpdateLinear
from .chunk_teacher import load_adaptation as _load_adaptation


@dataclass(frozen=True)
class Geometry:
    stem: int = 512
    width: int = 1280
    heads: int = 16
    groups: int = 16
    kernel: int = 128
    taps: tuple[int, ...] = (8, 12, 15, 18)
    rank: int = 16

    def __post_init__(self):
        axes = (self.stem, self.width, self.heads, self.groups, self.kernel, self.rank, *self.taps)
        if (
            any(type(v) is not int or v <= 0 for v in axes)
            or self.width % self.heads
            or self.width % self.groups
            or self.kernel % 2
            or self.rank > self.width
            or len(self.taps) != 4
            or self.taps != tuple(sorted(set(self.taps)))
            or self.depth > 48
        ):
            raise ValueError("Invalid XLS-R speech geometry")

    @property
    def depth(self):
        return self.taps[-1]

    @property
    def primary(self):
        early, _, middle, late = self.taps
        return early, middle, late


def _matches(value, size, reference):
    return (
        isinstance(value, Tensor)
        and value.shape == size
        and value.device == reference.device
        and value.dtype == reference.dtype
    )


def _lengths(lengths, x):
    if lengths is not None and (
        not isinstance(lengths, Tensor)
        or lengths.shape != (x.shape[0],)
        or lengths.device != x.device
        or lengths.dtype not in (torch.int32, torch.int64)
        or not ((lengths > 0) & (lengths <= x.shape[1]) & (lengths % 4 == 0)).all()
    ):
        raise ValueError("Invalid XLS-R frame counts")


class Stem(nn.Module):
    context = 80
    stride = 320

    def __init__(self, shape=Geometry()):
        super().__init__()
        self.shape = shape
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for k, s in zip(weights.KERNELS, weights.STRIDES, strict=True):
            channels = shape.stem if self.convs else 1
            self.convs.append(nn.Conv1d(channels, shape.stem, k, s, bias=True))
            self.norms.append(nn.LayerNorm(shape.stem))

    @classmethod
    def from_ssl(cls, state, shape=Geometry()):
        with torch.device("meta"):
            model = cls(shape)
        params = {}
        for key, target in model.state_dict().items():
            group, index, kind = key.split(".")
            layer = "conv" if group == "convs" else "layer_norm"
            source = f"feature_extractor.conv_layers.{index}.{layer}.{kind}"
            params[key] = weights.checked(state, source, target.shape)
        model.load_state_dict(params, assign=True)
        return model.requires_grad_(False).eval()

    def features(self, pcm: Tensor, past: Tensor | None = None):
        if (
            pcm.ndim != 2
            or not pcm.numel()
            or pcm.shape[1] % self.stride
            or pcm.dtype != self.convs[0].weight.dtype
            or pcm.device != self.convs[0].weight.device
            or not pcm.isfinite().all()
        ):
            raise ValueError("Expected complete finite 16 kHz waveform frames")
        if past is not None and (
            not _matches(past, (len(pcm), self.context), pcm) or not past.isfinite().all()
        ):
            raise ValueError("Invalid XLS-R waveform state")
        joined = F.pad(pcm, (self.context, 0)) if past is None else torch.cat((past, pcm), 1)
        h = joined[:, None] * 32
        for conv, norm in zip(self.convs, self.norms, strict=True):
            h = F.gelu(norm(conv(h).transpose(1, 2))).transpose(1, 2)
        return h.transpose(1, 2), joined[:, -self.context :].clone()

    def forward(self, pcm, past=None):
        return self.features(pcm, past)


@dataclass(frozen=True)
class State:
    offset: int
    tail: Tensor
    layers: tuple[tuple[Tensor, Tensor], ...]
    owner: object = field(repr=False)


class Block(nn.Module):
    projections = ("q", "k", "v", "out", "inner", "outer")

    def __init__(self, shape):
        super().__init__()
        self.heads = shape.heads
        d = shape.width
        self.norm = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.ff_norm = nn.LayerNorm(d)
        self.inner = nn.Linear(d, 4 * d)
        self.outer = nn.Linear(4 * d, d)

    def forward(self, x, mask, past):
        b, n, d = x.shape
        h = self.norm(x)
        q, k, v = (
            layer(h).view(b, n, self.heads, -1).transpose(1, 2)
            for layer in (self.q, self.k, self.v)
        )
        if past is not None:
            k = torch.cat((past[0], k), 2)
            v = torch.cat((past[1], v), 2)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(attended.transpose(1, 2).reshape(b, n, d))
        return x + self.outer(F.gelu(self.inner(self.ff_norm(x)))), (k, v)


class Context(nn.Module):
    def __init__(self, shape=Geometry(), causal=False):
        super().__init__()
        self.shape = shape
        self.causal = causal
        self.norm = nn.LayerNorm(shape.stem)
        self.project = nn.Linear(shape.stem, shape.width)
        kernel = shape.kernel // 2 + 1 if causal else shape.kernel
        self.position = nn.Conv1d(shape.width, shape.width, kernel, groups=shape.groups)
        self.blocks = nn.ModuleList(Block(shape) for _ in range(shape.depth))
        self._owner = object()

    @classmethod
    def from_ssl(cls, state, shape=Geometry()):
        with torch.device("meta"):
            model = cls(shape)
        targets = model.state_dict()
        params = {
            name: weights.checked(state, source, targets[name].shape)
            for name, source in weights.context_names(shape.depth).items()
        }
        params["position.weight"] = weights.position_weight(state, shape)
        model.load_state_dict(params, assign=True)
        return model.requires_grad_(False).eval()

    def _check_state(self, x, state):
        if (
            not isinstance(state, State)
            or state.owner is not self._owner
            or type(state.offset) is not int
            or state.offset < 4
            or state.offset % 4
        ):
            raise ValueError("State belongs to a different encoder or offset")
        s = self.shape
        tail = (len(x), s.width, s.kernel // 2)
        head = (len(x), s.heads, state.offset, s.width // s.heads)
        if (
            not _matches(state.tail, tail, x)
            or not isinstance(state.layers, tuple)
            or len(state.layers) != s.depth
            or any(
                not isinstance(pair, tuple)
                or len(pair) != 2
                or any(not _matches(v, head, x) for v in pair)
                for pair in state.layers
            )
        ):
            raise ValueError("Incompatible XLS-R stream cache")

    def _encode(self, x, lengths=None, state=None, stream=False):
        if (
            x.ndim != 3
            or not x.numel()
            or x.shape[1] % 4
            or x.shape[2] != self.shape.stem
            or x.dtype != self.project.weight.dtype
            or x.device != self.project.weight.device
        ):
            raise ValueError("Expected a nonempty batch of four-frame groups")
        _lengths(lengths, x)
        if state is not None:
            self._check_state(x, state)
        n = x.shape[1]
        mask = valid = None
        if lengths is not None:
            valid = torch.arange(n, device=x.device)[None] < lengths[:, None]
            mask = valid[:, None, None, :]
            x = x.masked_fill(~valid[:, :, None], 0)
        if not x.isfinite().all():
            raise ValueError("Nonfinite XLS-R input")
        h = self.project(self.norm(x))
        if valid is not None:
            h = h.masked_fill(~valid[:, :, None], 0)
        if self.causal and not stream:
            ticks = torch.arange(n, device=x.device) // 4
            allowed = ticks[:, None] >= ticks[None]
            mask = allowed if mask is None else mask & allowed
        pad = self.shape.kernel // 2
        frames = h.transpose(1, 2)
        window = (
            F.pad(frames, (pad, 0 if self.causal else pad))
            if state is None
            else torch.cat((state.tail, frames), -1)
        )
        h = h + F.gelu(self.position(window)[..., :n].transpose(1, 2))
        taps, layers = [], []
        for i, block in enumerate(self.blocks):
            h, pair = block(h, mask, None if state is None else state.layers[i])
            if stream:
                layers.append(pair)
            if i + 1 in self.shape.taps:
                taps.append(h if valid is None else h.masked_fill(~valid[:, :, None], 0))
        if stream:
            if not h.isfinite().all():
                raise ValueError("Nonfinite XLS-R stream output")
            offset = n if state is None else state.offset + n
            tail = window[:, :, -pad:].clone(memory_format=torch.contiguous_format)
            return tuple(taps), State(offset, tail, tuple(layers), self._owner)
        return tuple(taps)

    def forward(self, x, lengths=None):
        return self._encode(x, lengths)

    @torch.inference_mode()
    def step(self, x, state=None):
        if self.training or not self.causal or x.ndim != 3 or x.shape[1] != 4:
            raise ValueError("Streaming requires a causal encoder in eval mode and one tick")
        return self._encode(x, state=state, stream=True)

    def adaptation(self):
        return {k: p.detach().cpu().clone() for k, p in self.named_parameters() if p.requires_grad}


def load_checkpoint(directory):
    state = weights.read_checkpoint(directory)
    return Stem.from_ssl(state), Context.from_ssl(state)


def load_stem(directory):
    return Stem.from_ssl(weights.read_checkpoint(directory))


def _adapted(key):
    return key.startswith(("norm.", "position.")) or (
        key.startswith("blocks.") and key.split(".")[2] in ("norm", "ff_norm")
    )


def raw(teacher):
    if (
        not isinstance(teacher, Context)
        or teacher.training
        or teacher.causal
        or any(p.requires_grad for p in teacher.parameters())
    ):
        raise ValueError("Expected a frozen bidirectional XLS-R teacher in eval mode")
    shape = teacher.shape
    with torch.device("meta"):
        model = Context(shape, causal=True)
    params = teacher.state_dict()
    params["position.weight"] = params["position.weight"][..., : shape.kernel // 2 + 1]
    model.load_state_dict(
        {key: value.clone() if _adapted(key) else value for key, value in params.items()},
        assign=True,
    )
    return model.requires_grad_(False).eval()


def convert(teacher):
    model = raw(teacher)
    for name, p in model.named_parameters():
        p.requires_grad_(_adapted(name))
    for block in model.blocks:
        for name in block.projections:
            setattr(block, name, UpdateLinear(getattr(block, name), model.shape.rank))
    return model.train()


def _require_updates(model):
    if (
        not isinstance(model, Context)
        or not model.causal
        or not all(
            isinstance(getattr(block, name), UpdateLinear)
            for block in model.blocks
            for name in block.projections
        )
    ):
        raise ValueError("Expected an unmerged causal XLS-R adapter")


def load_adaptation(model, values):
    _require_updates(model)
    if not isinstance(values, Mapping) or not all(
        isinstance(value, Tensor) and value.layout == torch.strided for value in values.values()
    ):
        raise ValueError("Expected a tensor mapping for the XLS-R adapter")
    _load_adaptation(model, values)
    model._owner = object()


def merge(model):
    _require_updates(model)
    for block in model.blocks:
        for name in block.projections:
            setattr(block, name, getattr(block, name).merged())
    model._owner = object()
    return model.requires_grad_(False).eval()


class SelectedContext(nn.Module):
    def __init__(self, trunk, layers=None):
        super().__init__()
        if not isinstance(trunk, Context) or not trunk.causal:
            raise ValueError("A causal XLS-R trunk is required")
        self.trunk = trunk
        self.shape = trunk.shape
        self.layers = self.shape.primary if layers is None else tuple(layers)
        if (
            len(self.layers) != 3
            or any(type(k) is not int or k not in self.shape.taps for k in self.layers)
            or self.layers[0] != self.shape.taps[0]
            or self.layers != tuple(sorted(set(self.layers)))
        ):
            raise ValueError("Expected a registered three-tap XLS-R readout")
        self.indices = tuple(self.shape.taps.index(k) for k in self.layers)

    def select(self, outputs):
        return tuple(outputs[k] for k in self.indices)

    def forward(self, frames, lengths=None):
        return self.select(self.trunk(frames.half().float(), lengths))

    def step(self, frames, state=None):
        outputs, cache = self.trunk.step(frames.half().float(), state)
        return self.select(outputs), cache


class Speech(WaveContext):
    def __init__(self, stem, context, layers=None):
        nn.Module.__init__(self)
        self.context = SelectedContext(context, layers)
        if not isinstance(stem, Stem) or stem.shape.stem != context.shape.stem:
            raise ValueError("Incompatible XLS-R waveform and feature widths")
        self.stem = stem
        if any(p.requires_grad or p.dtype != torch.float32 for p in self.parameters()):
            raise ValueError("Speech requires frozen float32 weights")
        self.eval()

    @property
    def layers(self):
        return self.context.layers

    @torch.inference_mode()
    def forward(self, pcm, ticks=None):
        if pcm.ndim != 2 or not pcm.numel() or pcm.shape[1] % self.samples:
            raise ValueError("Supply complete 80 ms ticks")
        if ticks is not None and (
            not isinstance(ticks, Tensor)
            or ticks.shape != (len(pcm),)
            or ticks.device != pcm.device
            or ticks.dtype not in (torch.int32, torch.int64)
            or not ((ticks > 0) & (ticks <= pcm.shape[1] // self.samples)).all()
        ):
            raise ValueError("Invalid XLS-R tick counts")
        frames, _ = self.stem.features(pcm)
        return self.context(frames, None if ticks is None else ticks * 4)

    @torch.inference_mode()
    def step(self, pcm, state=None):
        if pcm.ndim != 2 or pcm.shape[1] != self.samples:
            raise ValueError("Expected one 1,280-sample XLS-R tick")
        if state is not None and (
            not isinstance(state, WaveState)
            or state.waveform is None
            or not isinstance(state.context, State)
        ):
            raise ValueError("Expected complete XLS-R speech state")
        frames, tail = self.stem.features(pcm, None if state is None else state.waveform)
        outputs, cache = self.context.step(frames, None if state is None else state.context)
        return outputs, WaveState(tail, cache)
