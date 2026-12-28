from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from adaptive_s2s.streaming_affect import (
    CausalLayer,
    EncoderConfig,
    LayerState,
    StreamingAffect,
)


@dataclass(frozen=True)
class DetailConfig:
    features: int = 42
    base_width: int = 768
    taps: tuple[int, ...] = (4, 8, 12)
    substep: int = 96
    width: int = 384
    heads: int = 6
    expansion: int = 3
    layers: int = 4
    kernel: int = 5
    frame_kernel: int = 3
    dilations: tuple[int, ...] = (1, 2, 4)
    hidden: int = 768
    dropout: float = 0.12

    def __post_init__(self):
        if (
            not self.taps
            or tuple(sorted(set(self.taps))) != self.taps
            or not self.dilations
            or min(
                self.features,
                self.base_width,
                self.substep,
                self.width,
                self.heads,
                self.hidden,
                self.layers,
                self.expansion,
                *self.taps,
                *self.dilations,
            )
            < 1
            or self.width % self.heads
            or self.width % len(self.taps)
            or min(self.kernel, self.frame_kernel) < 2
            or not 0 <= self.dropout < 1
        ):
            raise ValueError("Invalid frame resolution dimensions")


class TeacherInput(NamedTuple):
    frames: Tensor
    taps: tuple[Tensor, ...]


class BranchState(NamedTuple):
    frames: tuple[Tensor, ...]
    layers: tuple[LayerState, ...]


class ResolutionState(NamedTuple):
    base: tuple[LayerState, ...]
    detail: BranchState
    offset: int
    condition: str


def check_frames(x, features):
    if x.ndim != 3 or x.shape[-1] != features or not x.shape[1] or x.shape[1] % 4 or not x.shape[0]:
        raise ValueError("Expected a nonempty batch of whole four-frame ticks")


@torch.no_grad()
def frozen_taps(base: StreamingAffect, frames: Tensor, taps: tuple[int, ...], state=None):
    check_frames(frames, base.cfg.features)
    if (
        base.training
        or not taps
        or taps[0] < 1
        or tuple(sorted(set(taps))) != taps
        or taps[-1] > len(base.layers)
        or (state is not None and len(state) != len(base.layers))
    ):
        raise ValueError("Invalid base, tap order, or cache depth")
    normalized = (frames - base.center) / base.scale
    x = base.down(base.frame(normalized).reshape(len(frames), frames.shape[1] // 4, -1))
    updated = []
    features = []
    for i, layer in enumerate(base.layers):
        x, new = layer(x, None if state is None else state[i])
        if i + 1 in taps:
            features.append(F.layer_norm(x, (base.cfg.width,)))
        updated.append(new)
    return TeacherInput(normalized, tuple(features)), tuple(updated)


def regroup(
    frames: Tensor, condition: str, offset: int = 0, generator: torch.Generator | None = None
) -> Tensor:
    if condition == "ordered":
        return frames
    b, n, d = frames.shape
    sets = frames.reshape(b, n // 4, 4, d)
    if condition == "mean":
        return sets.mean(2, keepdim=True).expand_as(sets).reshape_as(frames)
    if condition == "reversed":
        return sets.flip(2).reshape_as(frames)
    if condition != "shuffled":
        raise ValueError("Unknown quartet transformation")
    if generator is None:
        g = torch.Generator().manual_seed(2713)
        random = torch.rand((1, offset + n // 4, 4), generator=g)[:, offset:].to(frames.device)
    else:
        random = torch.rand((b, n // 4, 4), generator=generator, device=frames.device)
    index = random.argsort(2).unsqueeze(-1).expand_as(sets)
    return sets.gather(2, index).reshape_as(frames)


class SubstepLayer(nn.Module):
    def __init__(self, cfg, dilation):
        super().__init__()
        d = cfg.substep
        self.context = (cfg.frame_kernel - 1) * dilation
        self.norm = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, cfg.frame_kernel, groups=d, dilation=dilation)
        self.project = nn.Linear(d, d)

    def forward(self, x, past=None):
        signal = self.norm(x).transpose(1, 2)
        if past is not None and past.shape != (*signal.shape[:2], self.context):
            raise ValueError("Inconsistent substep context")
        local = F.pad(signal, (self.context, 0)) if past is None else torch.cat((past, signal), -1)
        y = self.project(F.silu(self.conv(local).transpose(1, 2)))
        return x + y, local[:, :, -self.context :].clone()


class DetailBranch(nn.Module):
    def __init__(self, cfg: DetailConfig):
        super().__init__()
        self.cfg = cfg
        self.enter = nn.Sequential(
            nn.Linear(cfg.features, cfg.substep), nn.LayerNorm(cfg.substep), nn.SiLU()
        )
        self.blocks = nn.ModuleList(SubstepLayer(cfg, d) for d in cfg.dilations)
        self.project = nn.ModuleList(
            nn.Linear(cfg.base_width, cfg.width // len(cfg.taps)) for _ in cfg.taps
        )
        dim = 4 * cfg.substep + cfg.width
        self.join = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, cfg.width), nn.SiLU())
        tick_cfg = EncoderConfig(
            width=cfg.width,
            layers=cfg.layers,
            kernel=cfg.kernel,
            features=cfg.features,
            heads=cfg.heads,
            expansion=cfg.expansion,
            dropout=cfg.dropout,
        )
        self.layers = nn.ModuleList(CausalLayer(tick_cfg) for _ in range(cfg.layers))
        self.finish = nn.Sequential(
            nn.LayerNorm(cfg.width), nn.Linear(cfg.width, cfg.hidden), nn.LayerNorm(cfg.hidden)
        )

    def forward(
        self,
        source: TeacherInput,
        condition: str = "ordered",
        state: BranchState | None = None,
        offset: int = 0,
        generator: torch.Generator | None = None,
    ):
        check_frames(source.frames, self.cfg.features)
        b, n, _ = source.frames.shape
        if len(source.taps) != len(self.project) or any(
            x.shape != (b, n // 4, self.cfg.base_width) for x in source.taps
        ):
            raise ValueError("Missing or misaligned frozen features")
        if state is not None:
            if len(state.frames) != len(self.blocks) or len(state.layers) != len(self.layers):
                raise ValueError("Missing or unexpected detail cache")
            validate_layers(
                state.layers, b, offset, self.cfg.width, self.cfg.heads, self.cfg.kernel
            )
        elif offset != 0:
            raise ValueError("Cannot skip the beginning of an utterance")
        if condition == "shuffled" and self.training and generator is None:
            raise ValueError("Training requires an independent permutation generator")
        x = self.enter(regroup(source.frames, condition, offset, generator))
        frames = []
        for i, block in enumerate(self.blocks):
            x, local = block(x, None if state is None else state.frames[i])
            frames.append(local)
        projected = [project(h) for project, h in zip(self.project, source.taps, strict=True)]
        x = self.join(torch.cat([*projected, x.reshape(b, n // 4, -1)], -1))
        updated = []
        for i, layer in enumerate(self.layers):
            x, cache = layer(x, None if state is None else state.layers[i])
            updated.append(cache)
        return self.finish(x), BranchState(tuple(frames), tuple(updated))


def validate_layers(states, b, offset, width, heads, kernel):
    attention = (b, heads, offset, width // heads)
    if offset < 1 or any(
        s.keys.shape != attention
        or s.values.shape != attention
        or s.past.shape != (b, width, kernel - 1)
        for s in states
    ):
        raise ValueError("Cache is inconsistent with utterance length or batch")


class FrameResolution(nn.Module):
    def __init__(self, base: StreamingAffect, detail: DetailBranch):
        super().__init__()
        cfg = detail.cfg
        if (
            base.cfg.width != cfg.base_width
            or base.cfg.features != cfg.features
            or cfg.taps[-1] > len(base.layers)
        ):
            raise ValueError("Incompatible branch and backbone")
        self.base = base.requires_grad_(False).eval()
        self.detail = detail

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        return self

    def encode(
        self,
        frames: Tensor,
        state: ResolutionState | None = None,
        condition: str = "ordered",
        generator: torch.Generator | None = None,
    ):
        check_frames(frames, self.detail.cfg.features)
        offset = 0 if state is None else state.offset
        if state is not None:
            if condition != state.condition:
                raise ValueError("Cannot switch frame order during a turn")
            cfg = self.base.cfg
            validate_layers(state.base, len(frames), offset, cfg.width, cfg.heads, cfg.kernel)
        source, base = frozen_taps(
            self.base, frames, self.detail.cfg.taps, None if state is None else state.base
        )
        h, updated = self.detail(
            source, condition, None if state is None else state.detail, offset, generator
        )
        return h, ResolutionState(base, updated, offset + h.shape[1], condition)
