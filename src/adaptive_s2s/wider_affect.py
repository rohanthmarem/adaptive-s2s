from copy import deepcopy

import torch
from torch import nn

from .attribute_paths import AttributePaths


def _twice(tensor, axis, groups):
    if tensor.shape[axis] % groups:
        raise ValueError("Incompatible block width")
    return torch.cat(
        [chunk for x in tensor.chunk(groups, dim=axis) for chunk in (x, x)], dim=axis
    )


def _parameter(tensor, source):
    return nn.Parameter(tensor, requires_grad=source.requires_grad)


def _linear(layer, rng, *, inputs=1, outputs=1):
    weight = layer.weight.detach()
    bias = layer.bias.detach().clone()
    if outputs:
        weight = _twice(weight, 0, outputs)
        bias = _twice(bias, 0, outputs)
    if inputs:
        cuts = (
            torch.rand(
                weight.shape, device=weight.device, dtype=weight.dtype, generator=rng
            )
            * 0.4
            + 0.3
        )
        left = weight * cuts
        right = weight - left
        columns = zip(left.chunk(inputs, 1), right.chunk(inputs, 1), strict=True)
        weight = torch.cat([col for pair in columns for col in pair], 1)
    y, x = weight.shape
    out = nn.Linear(x, y, device="meta")
    out.weight = _parameter(weight, layer.weight)
    out.bias = _parameter(bias, layer.bias)
    return out


def _norm(layer, groups=1):
    (n,) = layer.normalized_shape
    norm = nn.LayerNorm(2 * n, eps=layer.eps, device="meta")
    for name in ("weight", "bias"):
        source = getattr(layer, name)
        setattr(norm, name, _parameter(_twice(source.detach(), 0, groups), source))
    return norm


def _depthwise(layer):
    if layer.groups != layer.in_channels or layer.out_channels != layer.in_channels:
        raise ValueError("Expected depthwise temporal convolution")
    d = 2 * layer.in_channels
    out = nn.Conv1d(d, d, layer.kernel_size, groups=d, device="meta")
    out.weight = _parameter(_twice(layer.weight.detach(), 0, 1), layer.weight)
    out.bias = _parameter(_twice(layer.bias.detach(), 0, 1), layer.bias)
    return out


@torch.no_grad()
def widen(model: AttributePaths, *, seed: int) -> AttributePaths:
    if (
        model.architecture != "joint"
        or model.valence.adapter is not None
        or model.activation.adapter is not None
    ):
        raise ValueError("Expected a joint encoder without local adapters")
    rng = torch.Generator(device=model.center.device).manual_seed(seed)
    out = deepcopy(model)
    out.down[0] = _linear(out.down[0], rng, inputs=0)
    out.down[1] = _norm(out.down[1])
    for b in out.blocks:
        b.heads *= 2
        b.local_norm = _norm(b.local_norm)
        b.local = _depthwise(b.local)
        b.norm = _norm(b.norm)
        b.qkv = _linear(b.qkv, rng, outputs=3)
        b.project = _linear(b.project, rng)
        b.ff[0] = _norm(b.ff[0])
        b.ff[1] = _linear(b.ff[1], rng)
        b.ff[-1] = _linear(b.ff[-1], rng)
    out.norm = _norm(out.norm)
    for pool in (out.activation, out.valence):
        pool.score[0] = _linear(pool.score[0], rng)
        pool.score[-1] = _linear(pool.score[-1], rng, outputs=0)
        pool.output = _norm(pool.output, groups=2)
    out.regressor = _linear(out.regressor, rng, inputs=2, outputs=0)
    return out.train(model.training)
