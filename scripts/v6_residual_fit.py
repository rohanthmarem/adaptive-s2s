from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from adaptive_s2s import residual_projection as rp
from scripts import v6_gated_views as base
from scripts.v6_cache import save

prior = base.prior
ref = prior.ref
SPEC = Path("experiments/encoder_v6/residual_projection_plan.json")
PLAN = json.loads(SPEC.read_bytes())
ARCH = PLAN["architecture"]
NAMES = ARCH["views"]
TAPS = ARCH["adapt"]
ARMS = tuple(PLAN["arms"])


class Listener(nn.Module):
    def __init__(self, cfg, width, rank, gain, seed):
        super().__init__()
        self.head = prior.network(cfg)
        self.update = rp.Update(len(TAPS), width, cfg["rank"], rank, gain, seed + 85000)

    def forward(self, current, recent, inputs, past):
        return self.head(self.update(current, inputs), self.update(recent, past))


def corrected(data, values):
    return replace(data, dev=replace(data.dev, x=values))


def augment(inputs, history, draw):
    recent = torch.empty_like(inputs)
    for tap in range(inputs.size(1)):
        recent[:, tap] = ref.augment(inputs[:, tap], history, draw)
    return recent


def validate(head, data):
    return prior.validation(head, data.dev.x, prior.references(data))


def learn(
    data,
    train,
    dev,
    seed,
    path,
    stamp,
    cfg=base.CFG,
    rank=ARCH["rank"],
    gain=ARCH["gain"],
):
    tr = data.train
    if path.exists() or path.with_suffix(".json").exists():
        raise ValueError("Cannot replace a fitted acoustic update")
    if train.shape[:2] != (len(tr.x), len(TAPS)) or dev.shape != (
        len(data.dev.x),
        *train.shape[1:],
    ):
        raise ValueError("Mismatched development split")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = Listener(cfg, train.shape[2], rank, gain, seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    losses = []
    for epoch in range(cfg["epochs"]):
        history = ref.schedules(tr.codes.numpy(), tr.actor, [seed + epoch * 100003])[0]
        draw = rng.random(len(tr.x))
        recent = ref.augment(tr.x, history, draw)
        past = augment(train, history, draw)
        order = torch.from_numpy(rng.permutation(len(tr.x)))
        model.train()
        for idx in order.split(cfg["batch"]):
            optimizer.zero_grad(set_to_none=True)
            output, views = model(tr.x[idx], recent[idx], train[idx], past[idx])
            loss = prior.risk(
                output, views, tr.target[idx], tr.codes[idx], cfg["auxiliary"]
            )
            (tr.weights[idx] * len(tr.x) * loss).mean().backward()
            optimizer.step()
        del past, recent
        with torch.no_grad():
            predictions = validate(
                model.head, corrected(data, model.update(data.dev.x, dev))
            )
        value = ref.cost(predictions, data.dev)
        if not np.isfinite(value):
            raise ValueError("Nonfinite development cross entropy")
        if not losses or value < min(losses):
            state = {
                k: v.detach().numpy().copy() for k, v in model.state_dict().items()
            }
            selected = predictions
        losses.append(value)
    scale, ce = ref.scale(selected, data.dev)
    save(
        path,
        stamp,
        state
        | {
            "inverse_temperature": np.array(scale),
            "score": np.array(ce),
            "trace": np.array(losses),
        },
    )


def restore(
    path, stamp, cfg=base.CFG, width=2048, rank=ARCH["rank"], gain=ARCH["gain"]
):
    fields = prior.bank.block(path, stamp, False)
    model = Listener(cfg, width, rank, gain, stamp.get("seed", 0))
    sizes = model.state_dict()
    if (
        set(fields) != set(sizes) | {"trace", "inverse_temperature", "score"}
        or any(a.dtype.kind != "f" or not np.isfinite(a).all() for a in fields.values())
        or any(
            fields[k].shape != t.shape or fields[k].dtype != np.float32
            for k, t in sizes.items()
        )
    ):
        raise ValueError("Invalid acoustic update state")
    trace = fields["trace"]
    if (
        trace.shape != (cfg["epochs"],)
        or fields["score"].shape
        or fields["inverse_temperature"].shape
        or not 0 < fields["score"] <= trace.min()
        or not 0.25 <= fields["inverse_temperature"] <= 3
    ):
        raise ValueError("Invalid acoustic calibration")
    model.load_state_dict({k: torch.from_numpy(fields[k]) for k in sizes}, strict=True)
    return model.eval().requires_grad_(False), {
        "trace": trace.tolist(),
        "epoch": int(np.argmin(trace)) + 1,
        "score": float(fields["score"]),
        "inverse_temperature": float(fields["inverse_temperature"]),
    }


def parity(x, merged, explicit, folded, split):
    rule = PLAN["evaluation"]["merge"]
    if (
        split not in ("development", "held")
        or x.shape != merged.shape
        or explicit.shape != folded.shape
        or explicit.shape[-1] != 8
        or not explicit.size
        or not all(np.isfinite(a).all() for a in (x, merged, explicit, folded))
    ):
        raise ValueError("Incomparable merged acoustic outputs")
    error = float(np.max(np.abs(x - merged)))
    delta = float(np.max(np.abs(explicit - folded)))
    bound = rule[split + "_max_absolute_calibrated_logits"]
    if error > rule[split + "_max_absolute_input"] or delta > bound:
        raise ValueError("Acoustic folding exceeds registered error")
    winners = folded.argmax(-1)
    changed = explicit.argmax(-1) != winners
    margin = (
        explicit.max(-1) - np.take_along_axis(explicit, winners[..., None], -1)[..., 0]
    )
    if np.any(margin > 2 * bound):
        raise ValueError("Decision changed outside the numerical tolerance")
    return {
        "max_input": error,
        "max_logits": delta,
        "decisions": int(changed.size),
        "flips": int(changed.sum()),
    }
