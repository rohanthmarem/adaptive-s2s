import math

import numpy as np
import torch
from torch.nn import functional as F

try:
    from inkling_duplex.rule_reader import RuleReader, validate
except ModuleNotFoundError as missing:
    if missing.name not in ("inkling_duplex", "inkling_duplex.rule_reader"):
        raise
    from rule_reader import RuleReader, validate


ARMS = ("reader", "shuffled")
SEEDS = (296311, 296312, 296313)
FIELDS = ("ids", "prior", "current", "cue")
EPOCHS = 12
BATCH = 64
LR = 0.001
WEIGHT_DECAY = 0.01
CLIP = 1.0


def _tensor(value, device):
    if type(value) is np.ndarray and value.dtype in (np.int64, np.bool_):
        return torch.from_numpy(value.copy(order="C")).to(device)
    if (
        not isinstance(value, torch.Tensor)
        or value.layout != torch.strided
        or value.is_meta
        or value.dtype not in (torch.int64, torch.bool)
    ):
        raise ValueError("Expected a dense integer or boolean table")
    return value.detach().to(device)


def _inputs(embedding, features):
    if not isinstance(embedding, torch.Tensor) or embedding.is_meta:
        raise ValueError("Expected a materialized input embedding table")
    if not isinstance(features, dict) or set(features) != set(FIELDS):
        raise ValueError("Expected only token IDs, prior and current user masks, and cue IDs")
    rows = tuple(_tensor(features[name], embedding.device) for name in FIELDS)
    validate(embedding, *rows)
    return rows


def _check_panel(panel):
    if (
        not isinstance(panel, dict)
        or set(panel) != set(ARMS)
        or any(not isinstance(row, list) or len(row) != len(SEEDS) for row in panel.values())
    ):
        raise ValueError("Expected a reader for each assigned arm and seed")


def _reload(state, device):
    if not isinstance(state, dict) or any(
        not isinstance(t, torch.Tensor) or t.requires_grad or t.device.type != "cpu"
        for t in state.values()
    ):
        raise ValueError("Expected detached CPU reader weights")
    reader = RuleReader.restore(state).to(device).eval().requires_grad_(False)
    if any(not torch.equal(x, state[key]) for key, x in reader.export().items()):
        raise ValueError("Rule reader changed on reload")
    return reader


def restore(states, device):
    _check_panel(states)
    return {arm: [_reload(state, device) for state in states[arm]] for arm in ARMS}


def _epoch(model, optimizer, embedding, inputs, labels, order):
    params = tuple(model.parameters())
    totals, norms = [], []
    for index in order.split(BATCH):
        optimizer.zero_grad(set_to_none=True)
        logits = model(embedding, *(x.index_select(0, index) for x in inputs))
        loss = F.binary_cross_entropy_with_logits(logits, labels.index_select(0, index).float())
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite rule reader loss")
        loss.backward()
        if any(p.grad is None for p in params):
            raise ValueError("Disconnected rule reader")
        norm = torch.nn.utils.clip_grad_norm_(params, CLIP, error_if_nonfinite=True, foreach=False)
        optimizer.step()
        peaks = torch.stack([p.detach().abs().amax() for p in params])
        if not torch.isfinite(peaks).all():
            raise FloatingPointError("Nonfinite rule reader weights after AdamW")
        totals.append(len(index) * float(loss.detach()))
        norms.append(float(norm))
    return {
        "mean_loss": math.fsum(totals) / len(order),
        "max_grad_norm": max(norms),
        "steps": len(totals),
    }


def _train(embedding, inputs, labels, seed, orders):
    device = embedding.device
    model = RuleReader(seed=seed).to(device).train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, foreach=False
    )
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed + 20000)
        for index in devices:
            torch.cuda.default_generators[index].manual_seed(seed + 20000)
        epochs = [
            {"epoch": i, **_epoch(model, optimizer, embedding, inputs, labels, order)}
            for i, order in enumerate(orders, 1)
        ]
    state = model.export()
    _reload(state, device)
    return state, {
        "seed": seed,
        "pooling": "reader",
        "epochs": epochs,
        "max_grad_norm": max(row["max_grad_norm"] for row in epochs),
        "steps": sum(row["steps"] for row in epochs),
        "reload_exact": True,
    }


@torch.inference_mode(False)
def fit(embedding, features, target, shuffled):
    inputs = _inputs(embedding, features)
    device = embedding.device
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Matched dropout streams require CPU or CUDA training")
    n = len(inputs[0])
    labels = {"reader": _tensor(target, device), "shuffled": _tensor(shuffled, device)}
    if any(y.dtype != torch.bool or y.shape != (n,) for y in labels.values()):
        raise ValueError("Expected one boolean per row for each training arm")
    states = {arm: [] for arm in ARMS}
    report = {arm: [] for arm in ARMS}
    with torch.enable_grad(), torch.autocast(device.type, enabled=False):
        for seed in SEEDS:
            rng = torch.Generator(device="cpu").manual_seed(seed + 10000)
            orders = [
                torch.randperm(n, generator=rng, device="cpu").to(device) for _ in range(EPOCHS)
            ]
            for arm in ARMS:
                state, row = _train(embedding, inputs, labels[arm], seed, orders)
                states[arm].append(state)
                report[arm].append(row)
    return states, report


@torch.no_grad()
def predict(models, embedding, features):
    _check_panel(models)
    inputs = _inputs(embedding, features)
    scores = {}
    for arm in ARMS:
        rows = []
        for reader in models[arm]:
            if (
                not isinstance(reader, RuleReader)
                or any(module.training for module in reader.modules())
                or any(p.requires_grad for p in reader.parameters())
            ):
                raise ValueError("Expected a frozen evaluation reader")
            chunks = [
                reader(embedding, *(x[start:start + BATCH] for x in inputs))
                for start in range(0, len(inputs[0]), BATCH)
            ]
            rows.append(torch.cat(chunks))
        scores[arm] = torch.stack(rows).cpu()
    return scores
