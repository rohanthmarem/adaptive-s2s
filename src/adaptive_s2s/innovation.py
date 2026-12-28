from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .resolution import check_frames, frozen_taps, validate_layers
from .streaming_affect import CausalLayer, LayerState, StreamingAffect


@dataclass(frozen=True)
class ChangeConfig:
    width: int = 320
    heads: int = 5
    layers: int = 4
    kernel: int = 5
    expansion: int = 3
    dropout: float = 0.12
    taps: tuple[int, ...] = (4, 8, 12)
    tapped_width: int = 768
    projection: int = 128
    prior_ticks: int = 6
    channels: int = 42

    def __post_init__(self):
        sizes = (
            self.width,
            self.heads,
            self.layers,
            self.expansion,
            self.tapped_width,
            self.projection,
            self.prior_ticks,
            self.channels,
            self.kernel,
            *self.taps,
        )
        if (
            any(type(v) is not int or v < 1 for v in sizes)
            or self.kernel < 2
            or self.width % self.heads
            or self.tapped_width % 2
            or not 0 <= self.dropout < 1
            or not self.taps
            or tuple(sorted(set(self.taps))) != self.taps
        ):
            raise ValueError("Invalid multiscale encoder dimensions")


class ChangeState(NamedTuple):
    total: Tensor
    layers: tuple[LayerState, ...]


class DualState(NamedTuple):
    anchor: tuple[LayerState, ...]
    parent: tuple[LayerState, ...]
    change: ChangeState
    offset: int
    centered: bool


def innovation(x: Tensor, prior: int, offset: int = 0, total: Tensor | None = None):
    if (
        x.ndim != 3
        or not all(x.shape)
        or not x.is_floating_point()
        or type(prior) is not int
        or prior < 1
        or type(offset) is not int
        or offset < 0
        or (total is None) != (offset == 0)
        or total is not None
        and (
            total.shape != (x.size(0), x.size(2))
            or total.device != x.device
            or total.dtype != torch.float32
        )
    ):
        raise ValueError("Expected aligned prefix statistics")
    prefix = x.cumsum(dim=1, dtype=torch.float32)
    if total is not None:
        prefix = prefix + total[:, None]
    count = torch.arange(1, x.size(1) + 1, device=x.device, dtype=torch.float32)
    estimate = prefix / (count + offset + prior)[None, :, None]
    return (x.float() - estimate).to(x.dtype), prefix[:, -1].clone()


def check_cache(states, batch, offset, config):
    if len(states) != config.layers:
        raise ValueError("Incorrect layer count in cache")
    validate_layers(states, batch, offset, config.width, config.heads, config.kernel)


class ChangePath(nn.Module):
    def __init__(self, cfg: ChangeConfig):
        super().__init__()
        self.cfg = cfg
        n = cfg.projection * len(cfg.taps)
        self.projections = nn.ModuleList(
            nn.Linear(cfg.tapped_width, cfg.projection, bias=False) for _ in cfg.taps
        )
        self.reduce = nn.Sequential(nn.Linear(n, cfg.width), nn.LayerNorm(cfg.width))
        self.layers = nn.ModuleList(CausalLayer(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)

    def forward(
        self,
        taps: tuple[Tensor, ...],
        centered: bool,
        state: ChangeState | None = None,
        offset: int = 0,
    ):
        cfg = self.cfg
        if (
            type(centered) is not bool
            or len(taps) != len(self.projections)
            or taps[0].ndim != 3
            or not all(taps[0].shape)
            or any(v.shape != taps[0].shape for v in taps)
            or taps[0].size(-1) not in (cfg.tapped_width, cfg.tapped_width // 2)
            or (state is None) != (offset == 0)
        ):
            raise ValueError("Expected aligned hidden states at all depths")
        if state is not None:
            check_cache(state.layers, taps[0].size(0), offset, cfg)
        smaller = taps[0].size(-1) != cfg.tapped_width
        parts = [
            layer(torch.cat((v, v), -1) if smaller else v)
            for v, layer in zip(taps, self.projections, strict=True)
        ]
        current = torch.cat(parts, -1)
        change, total = innovation(
            current, cfg.prior_ticks, offset, None if state is None else state.total
        )
        x = self.reduce(change if centered else current)
        layers = []
        for i, layer in enumerate(self.layers):
            x, cache = layer(x, None if state is None else state.layers[i])
            layers.append(cache)
        return self.norm(x), ChangeState(total, tuple(layers))


class DualScale(nn.Module):
    def __init__(
        self, anchor: StreamingAffect, parent: StreamingAffect, change: ChangePath, centered: bool
    ):
        super().__init__()
        cfg = change.cfg
        if (
            type(centered) is not bool
            or anchor.cfg.width != cfg.width
            or anchor.cfg.features != cfg.channels
            or parent.cfg.features != cfg.channels
            or parent.cfg.width not in (cfg.tapped_width, cfg.tapped_width // 2)
            or len(parent.layers) < cfg.taps[-1]
        ):
            raise ValueError("Incompatible small or large encoder")
        self.anchor = anchor.requires_grad_(False).eval()
        self.parent = parent.requires_grad_(False).eval()
        self.change = change
        self.centered = centered
        self.width = 2 * cfg.width

    def train(self, mode: bool = True):
        super().train(mode)
        self.anchor.eval()
        self.parent.eval()
        return self

    def encode(self, frames: Tensor, state: DualState | None = None):
        cfg = self.change.cfg
        check_frames(frames, cfg.channels)
        offset = 0 if state is None else state.offset
        if state is not None:
            if state.centered != self.centered:
                raise ValueError("Cannot switch centering within a turn")
            check_cache(state.anchor, len(frames), offset, self.anchor.cfg)
            check_cache(state.parent, len(frames), offset, self.parent.cfg)
        with torch.no_grad():
            base, small = self.anchor.encode(frames, None if state is None else state.anchor)
            features, big = frozen_taps(
                self.parent, frames, cfg.taps, None if state is None else state.parent
            )
        side, cache = self.change(
            features.taps, self.centered, None if state is None else state.change, offset
        )
        y = torch.cat((base, side), dim=-1)
        return y, DualState(small, big, cache, offset + y.size(1), self.centered)
