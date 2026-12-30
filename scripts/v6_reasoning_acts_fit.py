from __future__ import annotations

import hashlib
import time

import numpy as np
import torch
from torch.nn import functional as F

from inkling_duplex.reasoning_acts import ActAdapter, ActClassifier, ActReadout
from scripts.v6_reasoning_acts_inputs import digest, scale_apply, scale_fit, validate_probs
from scripts.v6_reasoning_acts_panel import panel, protocol


def cpu():
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise ValueError("CPU fitting requires one thread")


def readout(pack):
    hidden = torch.from_numpy(pack["hidden"])
    layer = ActReadout(torch.from_numpy(pack["norm"]), torch.from_numpy(pack["head"]))
    with torch.no_grad():
        error = (layer(hidden) - torch.from_numpy(pack["native"])).abs()
        bound = (torch.from_numpy(pack["native"]).abs() + 1) / 1024
        if not torch.isfinite(error).all() or (error > bound).any():
            raise ValueError("Local compact readout failed native parity")
    return hidden, layer


def _initialize(constructor, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return constructor().cpu()


def _weights(model):
    return {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}


def _restore(model, values):
    if set(model.state_dict()) != set(values) or any(
        v.dtype != np.float32 or v.shape != model.state_dict()[k].shape or not np.isfinite(v).all()
        for k, v in values.items()
    ):
        raise ValueError("Malformed model parameters")
    model.load_state_dict({k: torch.from_numpy(v) for k, v in values.items()}, strict=True)
    return model.eval().requires_grad_(False)


def _learn(model, seed, config, y, forward):
    spec = protocol()["adapter"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=spec["lr"], betas=tuple(spec["betas"]), eps=spec["eps"],
        weight_decay=spec["weight_decay"], foreach=False, fused=False
    )
    rng = np.random.Generator(np.random.PCG64(seed))
    targets = torch.from_numpy(y)
    if not len(targets) or targets.dtype != torch.long or targets.ndim != 1:
        raise ValueError("Expected nonempty training targets")
    batch = config["batch"]
    order = hashlib.sha256()
    for _ in range(config["epochs"]):
        indices = rng.permutation(len(y))
        order.update(memoryview(indices).cast("B"))
        permutation = torch.from_numpy(indices)
        total = 0.0
        for ix in permutation.split(batch):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(forward(ix), targets.index_select(0, ix))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), spec["clip_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach().item() * len(ix)
    return total / len(y), order.hexdigest()


def _fit_classifiers(features, acts, select, config, seeds):
    stats = scale_fit(features, select)
    x = torch.from_numpy(scale_apply(features[select], stats, np.ones(int(select.sum()), bool)))
    state = {"scale": stats}
    costs = {}
    for seed in seeds:
        start = time.perf_counter()
        model = _initialize(lambda: ActClassifier(x.shape[1]), seed)
        loss, _ = _learn(model, seed, config, acts[select], lambda ix: model(x.index_select(0, ix)))
        state.update({f"{seed}.{name}": value for name, value in _weights(model).items()})
        costs[str(seed)] = {"seconds": time.perf_counter() - start, "loss": loss}
    return state, costs


def _subset(state, prefix):
    return {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}


@torch.no_grad()
def _probabilities(features, state, valid, seeds):
    x = torch.from_numpy(scale_apply(features, state["scale"], valid))
    posterior = []
    for seed in seeds:
        model = _restore(_initialize(lambda: ActClassifier(x.shape[1]), seed), _subset(state, f"{seed}."))
        posterior.append(model(x).softmax(-1).numpy())
    probs = np.mean(posterior, axis=0, dtype=np.float32)
    probs[~valid] = 0
    validate_probs(probs, valid)
    return probs


def fit_cheap(data, acts):
    config = protocol()
    seeds = config["adapter"]["seeds"]
    state = {"id": data.bank["id"], "sequence": data.sequence}
    report = {}
    for route in config["cheap"]["act_inputs"]:
        started = time.perf_counter()
        x = data.cheap(route)
        oof = np.zeros((data.count, 3), np.float32)
        coverage = np.zeros(data.count, np.int32)
        costs = {}
        for fold in range(4):
            excluded = data.actor % 4 == fold
            train = data.valid & ~excluded
            test = data.valid & excluded
            if not train.any() or not test.any() or set(data.actor[train]).intersection(data.actor[test]):
                raise ValueError("Empty or overlapping actor fold")
            fitted, costs[str(fold)] = _fit_classifiers(x, acts, train, config["cheap"], seeds)
            oof[test] = _probabilities(x[test], fitted, np.ones(int(test.sum()), bool), seeds)
            coverage[test] += 1
        if not np.array_equal(coverage, data.valid):
            raise ValueError("Incomplete out-of-fold predictions")
        validate_probs(oof, data.valid)
        refit, costs["all"] = _fit_classifiers(x, acts, data.valid, config["cheap"], seeds)
        state.update({f"{route}.{k}": v for k, v in refit.items()})
        state[f"oof.{route}"] = oof
        report[route] = {
            "fits": costs, "seconds": time.perf_counter() - started,
            "oof_correct": int((oof.argmax(1)[data.valid] == acts[data.valid]).sum()),
            "valid": int(data.valid.sum()),
        }
    return state, report


def predict_cheap(data, state):
    data.reject_overlap(state["id"], state["sequence"])
    config = protocol()
    return {
        route: _probabilities(
            data.cheap(route), _subset(state, f"{route}."), data.valid, config["adapter"]["seeds"]
        )
        for route in config["cheap"]["act_inputs"]
    }


def fit_one(data, acts, pack, posterior, arm, seed):
    start = time.perf_counter()
    config = protocol()["adapter"]
    if arm not in config["fits"] or seed not in config["seeds"]:
        raise ValueError("Unregistered fit")
    grid = panel()
    hidden, layer = readout(pack)
    keep = np.flatnonzero(data.valid)
    raw = data.tokens(arm, posterior)
    stats = scale_fit(raw, data.valid)
    features = torch.from_numpy(scale_apply(raw, stats, data.valid))
    phrases = data.phrase[keep].astype(np.int64) - 1
    prompts = torch.from_numpy(grid.rows[phrases].ravel())
    labels = grid.targets[phrases[:, None], np.arange(24), acts[keep, None]].ravel()
    donors = data.donors(seed)[keep] if arm == "shuffled" else keep
    sources = torch.from_numpy(np.repeat(donors, 24))
    model = _initialize(ActAdapter, seed)
    if sum(p.numel() for p in model.parameters()) != config["parameters"]:
        raise ValueError("Adapter parameter count changed")
    initial = digest(_weights(model))
    with torch.no_grad():
        h, x = hidden[:16], features[:16]
        if not torch.equal(model(h, x), h) or not torch.equal(model(h, x, enabled=False), h):
            raise ValueError("Nonidentity adapter at initialization")

    def forward(ix):
        h = hidden.index_select(0, prompts.index_select(0, ix))
        x = features.index_select(0, sources.index_select(0, ix))
        return layer(model(h, x))

    loss, schedule = _learn(model, seed, config, labels, forward)
    weights = _weights(model)
    clone = _restore(_initialize(ActAdapter, seed), weights)
    with torch.no_grad():
        if (
            not torch.equal(model(h, x), clone(h, x))
            or not torch.equal(clone(h, x, enabled=False), h)
            or not torch.equal(clone(h, x, valid=torch.zeros(len(h), dtype=torch.bool)), h)
        ):
            raise ValueError("Reload or adapter bypass drift")
    return {"scale": stats, **weights}, {
        "initial": initial, "schedule": schedule, "loss": loss, "actions": len(labels), "arm": arm, "seed": seed,
        "seconds": time.perf_counter() - start, "identity": True, "reload": True,
    }


@torch.no_grad()
def _forward(model, layer, hidden, grid, phrase, valid, slots, batch):
    prompts = torch.from_numpy(grid.rows[phrase].ravel())
    rows = torch.arange(len(phrase)).repeat_interleave(24)
    available = torch.from_numpy(valid)
    audio = torch.from_numpy(slots)
    result = torch.empty((len(rows), 4), dtype=torch.float32)
    for start in range(0, len(rows), batch):
        span = slice(start, start + batch)
        ids = rows[span]
        values = model(
            hidden.index_select(0, prompts[span]), audio.index_select(0, ids),
            valid=available.index_select(0, ids),
        )
        result[span] = layer(values)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite held output")
    return result.reshape(len(phrase), 24, 4).numpy()


def predict_one(data, pack, posterior, state, arm, seed):
    config = protocol()["adapter"]
    if arm not in config["fits"] or seed not in config["seeds"]:
        raise ValueError("Unregistered prediction")
    grid = panel()
    hidden, layer = readout(pack)
    model = _restore(_initialize(ActAdapter, seed), {k: v for k, v in state.items() if k != "scale"})
    slots = scale_apply(data.tokens(arm, posterior), state["scale"], data.valid)
    phrases = data.phrase.astype(np.int64) - 1

    def predict(inputs, lines=phrases):
        return _forward(model, layer, hidden, grid, lines, data.valid, inputs, config["batch"])

    values = {arm: predict(slots)}
    if arm == "continuous":
        donors = data.donors()
        values["reversed_deltas"] = predict(slots[:, [0, 2, 1]])
        values["opposite_gloss"] = predict(slots, phrases ^ 1)
        values["cyclic_audio"] = predict(slots[donors])
        if not np.array_equal(values["cyclic_audio"], values[arm][donors]):
            raise ValueError("Blind audio substitution failed exact donor replay")
    return values
