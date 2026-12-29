import math

import torch
from torch.nn import functional as F

try:
    from inkling_duplex.grounded import Grounded, _validate
except ModuleNotFoundError as missing:
    if missing.name not in ("inkling_duplex", "inkling_duplex.grounded"):
        raise
    from grounded import Grounded, _validate


ARMS = ("attention", "mean", "shuffled")
SEEDS = (296311, 296312, 296313)
FIELDS = ("hidden", "lengths", "prior", "current", "cue")
EPOCHS = 12
BATCH = 64
LR = 0.002
WEIGHT_DECAY = 0.01
CLIP = 1.0


def _features(features):
    if not isinstance(features, dict) or set(features) != set(FIELDS):
        raise ValueError("Expected only hidden states, lengths, two turn masks and cue IDs")
    tensors = tuple(features[key] for key in FIELDS)
    _validate(*tensors)
    hidden = tensors[0]
    if hidden.shape[1] > 192:
        raise ValueError("Grounded prompts must fit in 192 tokens")
    if any(not x.isfinite().all() for x in hidden.split(BATCH)):
        raise ValueError("Nonfinite frozen features")
    return tuple(x.detach() for x in tensors)


def _pooling(arm):
    return "mean" if arm == "mean" else "attention"


def _check_panel(panel):
    if (
        not isinstance(panel, dict)
        or set(panel) != set(ARMS)
        or any(not isinstance(rows, list) or len(rows) != len(SEEDS) for rows in panel.values())
    ):
        raise ValueError("Expected one grounded reader per registered arm and seed")


def _reload(arm, state, device):
    if not isinstance(state, dict) or any(
        not isinstance(x, torch.Tensor) or x.device.type != "cpu" or x.requires_grad
        for x in state.values()
    ):
        raise ValueError("Expected detached CPU checkpoints")
    reader = Grounded.restore(state, pooling=_pooling(arm)).to(device).eval().requires_grad_(False)
    if any(not torch.equal(x, state[key]) for key, x in reader.export().items()):
        raise ValueError("Grounded weights changed on reload")
    return reader


def restore(states, device):
    _check_panel(states)
    return {arm: [_reload(arm, state, device) for state in states[arm]] for arm in ARMS}


def _epoch(reader, optimizer, inputs, target, order):
    params = tuple(reader.parameters())
    totals, norms = [], []
    for index in order.split(BATCH):
        optimizer.zero_grad(set_to_none=True)
        logits = reader(*(x.index_select(0, index) for x in inputs))
        loss = F.binary_cross_entropy_with_logits(logits, target.index_select(0, index).float())
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite grounded loss")
        loss.backward()
        if any(p.grad is None for p in params):
            raise ValueError("Disconnected action reader")
        norm = torch.nn.utils.clip_grad_norm_(params, CLIP, error_if_nonfinite=True, foreach=False)
        optimizer.step()
        peaks = torch.stack([p.detach().abs().amax() for p in params])
        if not torch.isfinite(peaks).all():
            raise FloatingPointError("Nonfinite grounded weights after AdamW")
        totals.append(len(index) * float(loss.detach()))
        norms.append(float(norm))
    return {
        "mean_loss": math.fsum(totals) / len(order),
        "max_grad_norm": max(norms),
        "steps": len(totals),
    }


def _train(arm, seed, inputs, labels, orders):
    reader = Grounded(seed=seed, pooling=_pooling(arm)).to(labels.device)
    optimizer = torch.optim.AdamW(
        reader.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, foreach=False
    )
    epochs = [
        {"epoch": number, **_epoch(reader, optimizer, inputs, labels, order)}
        for number, order in enumerate(orders, 1)
    ]
    state = reader.export()
    _reload(arm, state, labels.device)
    return state, {
        "seed": seed,
        "pooling": reader.pooling,
        "epochs": epochs,
        "max_grad_norm": max(row["max_grad_norm"] for row in epochs),
        "steps": sum(row["steps"] for row in epochs),
        "reload_exact": True,
    }


@torch.inference_mode(False)
def fit(features, target, shuffled):
    inputs = _features(features)
    hidden = inputs[0]
    for labels in (target, shuffled):
        if (
            not isinstance(labels, torch.Tensor)
            or labels.dtype != torch.bool
            or labels.layout != torch.strided
            or labels.device != hidden.device
            or labels.shape != (len(hidden),)
        ):
            raise ValueError("Expected aligned boolean training labels and shuffled control")
    states = {arm: [] for arm in ARMS}
    report = {arm: [] for arm in ARMS}
    with torch.enable_grad(), torch.autocast(hidden.device.type, enabled=False):
        for seed in SEEDS:
            rng = torch.Generator(device="cpu").manual_seed(seed + 10000)
            orders = [
                torch.randperm(len(hidden), generator=rng, device="cpu").to(hidden.device)
                for _ in range(EPOCHS)
            ]
            for arm in ARMS:
                labels = shuffled if arm == "shuffled" else target
                state, record = _train(arm, seed, inputs, labels, orders)
                states[arm].append(state)
                report[arm].append(record)
    return states, report


@torch.no_grad()
def predict(models, features):
    _check_panel(models)
    inputs = _features(features)
    scores = {}
    for arm in ARMS:
        rows = []
        for model in models[arm]:
            if (
                not isinstance(model, Grounded)
                or model.pooling != _pooling(arm)
                or model.training
                or any(p.requires_grad for p in model.parameters())
            ):
                raise ValueError("Expected the frozen reader for each assigned arm")
            chunks = [
                model(*(x[start:start + BATCH] for x in inputs))
                for start in range(0, len(inputs[0]), BATCH)
            ]
            rows.append(torch.cat(chunks))
        scores[arm] = torch.stack(rows).cpu()
    return scores
