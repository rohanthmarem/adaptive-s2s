from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .gated_stream import SelectedContext
from .gated_wave import GatedContext, Geometry, State, buckets
from .voice_directions import Selection

FRAMES = 4
MAX_TICKS = 375


def kv_bytes(shape: Geometry, ticks: int) -> int:
    if type(ticks) is not int or not 1 <= ticks <= MAX_TICKS:
        raise ValueError("Expected 1 to 375 complete speech ticks")
    return shape.depth * 2 * ticks * FRAMES * shape.width * 4


@dataclass(slots=True, eq=False)
class _Lease:
    owner: object
    layers: tuple[tuple[Tensor, Tensor], ...]
    offset: int = 0
    tail: Tensor | None = None
    busy: bool = False
    lock: Lock = field(default_factory=Lock)

    def release(self):
        self.layers = ()
        self.tail = None

    def move(self, offset=0, tail=None):
        result = Cursor(_Lease(self.owner, self.layers, offset, tail))
        self.release()
        return result


@dataclass(frozen=True, slots=True, eq=False)
class Cursor:
    _lease: _Lease = field(repr=False)

    @property
    def offset(self) -> int:
        return self._lease.offset


def _append(block, x, relative, pair, offset):
    heads = block.shape.heads

    def split(t):
        return t.view(1, FRAMES, heads, -1).transpose(1, 2)

    h = block.norm(x)
    q, k, v = (split(op(h)) for op in (block.q, block.k, block.v))
    keys, values = pair
    keys.narrow(2, offset, FRAMES).copy_(k)
    values.narrow(2, offset, FRAMES).copy_(v)
    if offset:
        end = offset + FRAMES
        k, v = keys.narrow(2, 0, end), values.narrow(2, 0, end)
    gates = block.gate(split(h)).reshape(1, heads, FRAMES, 2, 4).sum(-1).sigmoid()
    a, g = gates.chunk(2, -1)
    bias = (a * (g * block.gate_scale - 1) + 2) * relative
    context = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    x = x + block.out(context.transpose(1, 2).reshape_as(x))
    return x + block.outer(F.gelu(block.inner(block.ff_norm(x))))


class TurnKV(GatedContext):
    def __init__(self, source: GatedContext, *, max_ticks: int):
        nn.Module.__init__(self)
        if (
            type(source) is not GatedContext
            or not source.causal
            or any(m.training for m in source.modules())
            or any(
                p.requires_grad or p.device.type != "cpu" or p.dtype != torch.float32
                for p in source.parameters()
            )
            or any(
                type(getattr(block, name)) is not nn.Linear
                for block in source.blocks
                for name in block.projections
            )
        ):
            raise ValueError("Expected a merged, frozen, causal FP32 CPU trunk")
        self.shape = source.shape
        self.causal = True
        self.training = False
        self.norm = source.norm
        self.project = source.project
        self.position = source.position
        self.bias = source.bias
        self.blocks = source.blocks
        self._owner = object()
        self.max_ticks = max_ticks
        self.max_kv_bytes = kv_bytes(self.shape, max_ticks)
        keys = torch.arange(FRAMES - FRAMES * max_ticks, FRAMES, device="cpu")
        queries = torch.arange(FRAMES, device="cpu")
        relative = self.bias(buckets(keys[None] - queries[:, None], self.shape))
        self.register_buffer("_relative", relative.permute(2, 0, 1), persistent=False)

    @torch.inference_mode()
    def begin(self, ticks: int | None = None) -> Cursor:
        ticks = self.max_ticks if ticks is None else ticks
        if kv_bytes(self.shape, ticks) > self.max_kv_bytes:
            raise ValueError("Turn exceeds configured speech capacity")
        shape = self.shape
        storage = torch.empty(
            (shape.depth, 2, 1, shape.heads, ticks * FRAMES, shape.width // shape.heads),
            device="cpu",
            dtype=torch.float32,
        )
        return Cursor(_Lease(self._owner, tuple(layer.unbind() for layer in storage.unbind())))

    @contextmanager
    def _locked(self, state, *, allow_busy=False):
        if not isinstance(state, Cursor) or state._lease.owner is not self._owner:
            raise ValueError("Foreign speech cursor")
        lease = state._lease
        with lease.lock:
            if not lease.layers:
                raise ValueError("Stale or cancelled speech cursor")
            if lease.busy and not allow_busy:
                raise ValueError("Speech tick in progress")
            yield lease

    def cancel(self, state: Cursor):
        with self._locked(state, allow_busy=True) as lease:
            lease.release()

    def reset(self, state: Cursor) -> Cursor:
        with self._locked(state) as lease:
            return lease.move()

    def snapshot(self, state: Cursor) -> State:
        with self._locked(state) as lease:
            if lease.tail is None:
                raise ValueError("No completed speech tick")
            layers = tuple(
                tuple(t.narrow(2, 0, lease.offset).clone() for t in pair) for pair in lease.layers
            )
            return State(lease.offset, lease.tail.clone(), layers)

    def _tick(self, x, lease, tail, layers):
        offset = lease.offset
        pad = self.shape.kernel // 2
        h = self.project(self.norm(x))
        frame = h.transpose(1, 2)
        window = torch.cat((tail, frame), -1) if offset else F.pad(frame, (pad, 0))
        h = h + F.gelu(self.position(window)[..., :FRAMES].transpose(1, 2))
        relative = self._relative[:, :, -(offset + FRAMES) :]
        taps = []
        for i, (block, pair) in enumerate(zip(self.blocks, layers, strict=True), 1):
            if not lease.layers:
                raise ValueError("Cancelled speech tick")
            h = _append(block, h, relative, pair, offset)
            if i in self.shape.taps:
                taps.append(h)
        return tuple(taps), window[:, :, -pad:].clone()

    @torch.inference_mode()
    def step(self, x: Tensor, state: Cursor | None = None) -> tuple[tuple[Tensor, ...], Cursor]:
        if (
            self.training
            or torch.is_autocast_enabled("cpu")
            or not isinstance(x, Tensor)
            or x.layout != torch.strided
            or x.shape != (1, FRAMES, self.shape.stem)
            or x.device.type != "cpu"
            or x.dtype != torch.float32
            or not torch.isfinite(x).all()
        ):
            raise ValueError("Expected one finite four-frame FP32 CPU speech tick")
        if state is None:
            state = self.begin()
        with self._locked(state) as lease:
            if lease.offset + FRAMES > lease.layers[0][0].size(2):
                raise ValueError("Speech cache capacity exceeded")
            layers, tail = lease.layers, lease.tail
            lease.busy = True
        try:
            taps, tail = self._tick(x, lease, tail, layers)
        except BaseException:
            with lease.lock:
                lease.release()
            raise
        with self._locked(state, allow_busy=True) as lease:
            return taps, lease.move(state.offset + FRAMES, tail)


def cached_selection(source: SelectedContext, *, max_ticks: int) -> SelectedContext:
    if type(source) is Selection:
        return Selection(TurnKV(source.trunk, max_ticks=max_ticks)).eval()
    if type(source) is SelectedContext:
        return SelectedContext(TurnKV(source.trunk, max_ticks=max_ticks), source.layers).eval()
    raise ValueError("Expected the gated or directional speech selector")
