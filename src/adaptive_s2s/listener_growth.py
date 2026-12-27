from copy import deepcopy
from dataclasses import replace

import torch

from .streaming_affect import StreamingAffect
from .wider_affect import _depthwise, _linear, _norm


@torch.no_grad()
def grow(parent: StreamingAffect, *, seed: int) -> StreamingAffect:
    cfg = parent.cfg
    if cfg.width % 4:
        raise ValueError("Each attention score quarter must have the same width")
    rng = torch.Generator(device=parent.center.device).manual_seed(seed)
    child = deepcopy(parent)
    child.cfg = replace(
        cfg, width=cfg.width * 2, heads=cfg.heads * 2, pool_width=cfg.pool_width * 2
    )
    child.frame[0] = _linear(child.frame[0], rng, inputs=0)
    child.frame[1] = _norm(child.frame[1])
    child.down[0] = _linear(child.down[0], rng, inputs=4)
    child.down[1] = _norm(child.down[1])
    for layer in child.layers:
        layer.heads *= 2
        layer.local_norm = _norm(layer.local_norm)
        layer.local = _depthwise(layer.local)
        layer.norm = _norm(layer.norm)
        layer.qkv = _linear(layer.qkv, rng, outputs=3)
        layer.project = _linear(layer.project, rng)
        layer.ff[0] = _norm(layer.ff[0])
        layer.ff[1] = _linear(layer.ff[1], rng)
        layer.ff[-1] = _linear(layer.ff[-1], rng)
    child.norm = _norm(child.norm)
    pool = child.pool
    if pool.adapter is not None:
        pool.adapter.up = _linear(pool.adapter.up, rng)
        pool.adapter.local = _depthwise(pool.adapter.local)
        pool.adapter.down = _linear(pool.adapter.down, rng)
    pool.score[0] = _linear(pool.score[0], rng)
    pool.score[-1] = _linear(pool.score[-1], rng, outputs=0)
    pool.output = _norm(pool.output, groups=2)
    for head in (child.head, child.listener):
        head[1] = _linear(head[1], rng, inputs=2, outputs=0)
    return child.train(parent.training)
