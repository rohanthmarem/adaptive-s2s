from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from adaptive_s2s import listener_channel as lc
from scripts import v6_deep_voice_reader as deep
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

gated = deep.baseline
prior = deep.prior
ref = prior.ref
pca = deep.pca
sha = deep.pool.sha
CFG = deep.CFG
SEEDS = deep.SEEDS
DOMAINS = deep.DOMAINS
DEV = deep.pool.DEV
SPEC = deep.pool.SPEC.with_name("listener_channel_plan.json")
PLAN = json.loads(SPEC.read_bytes())
TRAINING = PLAN["training"]
ARMS = PLAN["arms"]
NAMES = tuple(sorted(set().union(*PLAN["views"].values())))
ROOT = deep.pool.ROOT.parent.parent / "listener_channel"
FIT = SPEC.with_name("listener_channel_fit.json")
PRED = SPEC.with_name("listener_channel_predictions.json")
OUT = SPEC.with_name("listener_channel_test.json")


def design():
    if (
        committed(SPEC) != PLAN
        or CFG != deep.design()
        or CFG["names"] != PLAN["controls"]
        or TRAINING["epochs"] != CFG["epochs"]
        or TRAINING["exponents"] != CFG["exponents"]
        or TRAINING["actor_weight"] != 0.35
        or PLAN["views"]["deep"] != deep.ARMS["pair"]
        or PLAN["views"]["late"] != gated.pool.PLAN["views"]["late"]
        or PLAN["views"]["wide"] != prior.PLAN["views"]["wide"]
        or len(SEEDS) != 3
        or len(NAMES) != 9
        or any(sha(Path(key)) != expected for key, expected in PLAN["pins"].items())
    ):
        raise ValueError("Changed listener channel design")
    return CFG


def signature():
    paths = [
        SPEC,
        Path("src/adaptive_s2s/listener_channel.py"),
        Path("scripts/v6_listener_channel.py"),
        prior.pool.FIT,
        gated.pool.FIT,
        deep.pool.FIT,
    ]
    return {"files": {str(path): sha(path) for path in paths}, "previous": deep.signature()}


def lineage(parts):
    return deep.lineage.successor(
        deep.lineage.deep(parts, sha(deep.pool.FIT)),
        committed(deep.pool.PRED),
        sha(FIT),
        sha(deep.pool.PRED),
    )


def check_inputs(values, expected, n):
    if (
        set(values) != set(expected)
        or n < 1
        or any(
            x.ndim != 2
            or len(x) != n
            or x.dtype != np.float32
            or not np.isfinite(x).all()
            or prior.src.array_hash(x) != expected[name]
            for name, x in values.items()
        )
    ):
        raise ValueError("Changed channel input features")


def inputs(split):
    dev = split == DEV
    if not dev and (split not in DOMAINS or not FIT.is_file()):
        raise ValueError("Unregistered domain or missing model lock")

    def record(pool):
        return committed(pool.INPUTS) if dev else committed(pool.PRED)["sources"][split]

    anchor = record(prior.pool)
    middle = record(gated.pool)
    extra = record(deep.pool)
    n = anchor["rows"]
    base, raw = prior.pool.sources(split)
    if raw != anchor or raw != middle["original"] or middle["rows"] != n or extra["rows"] != n:
        raise ValueError("Anchor or row mismatch")
    values = {k: base[k] for k in PLAN["views"]["wide"]}
    del base
    observed, report = gated.pool.collect(split, "wf")
    if report != middle["parts"]["wf"]:
        raise ValueError("Changed intermediate features")
    values.update({k: observed[k] for k in ["wf8", "wf12", "wf16"]})
    del observed
    observed, report = deep.pool.collect(split)
    if report != {k: v for k, v in extra.items() if k != "hashes"} or any(
        extra["hashes"][k] != middle["hashes"][k] for k in deep.pool.REUSED
    ):
        raise ValueError("Changed full-depth trial")
    values["pair24"] = observed["pair24"]
    del observed
    expected = {
        k: (
            extra["hashes"][k]
            if k == "pair24"
            else anchor["arrays"][k]
            if k == "final"
            else middle["hashes"][k]
        )
        for k in NAMES
    }
    check_inputs(values, expected, n)
    return values, {"rows": n, "hashes": expected}


def projections(train):
    rows, _ = inputs(DEV)
    anchor = committed(prior.pool.FIT)["metadata"]["projection"]
    middle = committed(gated.pool.FIT)["metadata"]["projection"]
    extra = committed(deep.pool.FIT)["metadata"]["projection"]
    outputs = [{} for _ in CFG["exponents"]]
    bases, hashes = prior.projections({"final": rows["final"]}, train, prior.signature(), False)
    if hashes["final"] != anchor["final"]:
        raise ValueError("Prior final layer changed")
    for key in NAMES:
        x = rows.pop(key)
        if key != "final":
            bank = deep if key == "pair24" else gated
            path = bank.pool.ROOT / "pca" / f"{key}.npz"
            basis, checksum = pca.basis(
                path, x, train, bank.signature() | {"view": key}, False, CFG["rank"]
            )
            if checksum != (extra if bank is deep else middle)[key]:
                raise ValueError("Different selected basis")
            bases[key] = basis
            hashes[key] = checksum
        for power, mapping in zip(CFG["exponents"], outputs, strict=True):
            mapping[key] = pca.reduce(bases[key], x, power)
        del x
    return outputs, bases, hashes


def join(values, arm, rank):
    if arm not in ARMS or set(values) != set(NAMES):
        raise ValueError("Unexpected channel arm or taps")
    shape = (len(values["small"]), rank)
    if not shape[0] or any(
        x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all()
        for x in values.values()
    ):
        raise ValueError("Incompatible listener inputs")
    return np.concatenate([values[k] for k in PLAN["views"][ARMS[arm][0]]], 1)


def targets(raw, arm, seed):
    rule = ARMS[arm][2]
    if rule == "off":
        return None
    mask = raw["train"]
    if mask.dtype != np.bool_ or mask.ndim != 1 or not mask.any() or mask.all():
        raise ValueError("Missing disjoint training split")
    labels, classes, actors = (raw[k][mask] for k in ("y", "classes", "actor"))
    lc.check_intent(labels, classes, actors)
    if rule == "permuted":
        labels = lc.permute(labels, classes, actors, TRAINING["permutation_salt"] + seed)
    elif rule != "intended":
        raise ValueError("Unknown level of supervision")
    return torch.as_tensor(labels, dtype=torch.long)


def network(arm, cfg):
    return lc.ListenerChannel(
        cfg["rank"],
        cfg["hidden"],
        cfg["fusion"],
        cfg["dropout"],
        cfg["whole_view_dropout"],
        ARMS[arm][1],
        TRAINING["initial_diagonal"],
    )


def objective(outputs, votes, codes, labels, cfg):
    joint, views, intended = outputs
    ce = prior.risk(joint, views, votes, codes, cfg["auxiliary"])
    if labels is None:
        return ce
    return ce + TRAINING["actor_weight"] * F.cross_entropy(intended, labels, reduction="none")


def learn(data, labels, arm, seed, path, meta, cfg=CFG):
    if path.exists() or path.with_suffix(".json").exists():
        raise ValueError("Checkpoint already exists")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    tr, dev = data.train, data.dev
    model = network(arm, cfg)
    if (ARMS[arm][2] == "off") != (labels is None) or (
        labels is not None and (labels.shape != tr.codes.shape or labels.dtype != torch.long)
    ):
        raise ValueError("Misaligned intent targets")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    histories = prior.references(data)
    losses = []
    for epoch in range(cfg["epochs"]):
        history = ref.schedules(tr.codes.numpy(), tr.actor, [seed + epoch * 100003])[0]
        recent = ref.augment(tr.x, history, rng.random(len(tr.x)))
        order = torch.from_numpy(rng.permutation(len(tr.x)))
        model.train()
        for idx in order.split(cfg["batch"]):
            optimizer.zero_grad(set_to_none=True)
            output = model.components(tr.x[idx], recent[idx])
            loss = objective(
                output, tr.target[idx], tr.codes[idx], None if labels is None else labels[idx], cfg
            )
            (tr.weights[idx] * len(tr.x) * loss).mean().backward()
            optimizer.step()
        predictions = prior.validation(model, dev.x, histories)
        value = ref.cost(predictions, dev)
        if not np.isfinite(value):
            raise ValueError("Nonfinite development loss")
        if not losses or value < min(losses):
            state = {k: p.detach().cpu().numpy().copy() for k, p in model.state_dict().items()}
            selected = predictions
        losses.append(value)
    scale, ce = ref.scale(selected, dev)
    save(
        path,
        meta,
        state
        | {
            "trace": np.array(losses),
            "inverse_temperature": np.array(scale),
            "score": np.array(ce),
        },
    )


def load(path, meta, arm, cfg=CFG):
    data = prior.bank.block(path, meta, False)
    model = network(arm, cfg)
    state = model.state_dict()
    if set(data) != set(state) | {"score", "trace", "inverse_temperature"} or any(
        v.dtype.kind != "f" or not np.isfinite(v).all() for v in data.values()
    ):
        raise ValueError("Invalid checkpoint contents")
    if any(data[k].shape != v.shape or data[k].dtype != np.float32 for k, v in state.items()):
        raise ValueError("Mismatched view network")
    trace = data["trace"]
    if (
        trace.shape != (cfg["epochs"],)
        or data["score"].shape
        or data["inverse_temperature"].shape
        or not 0 < data["score"] <= trace.min()
        or not 0.25 <= data["inverse_temperature"] <= 3
    ):
        raise ValueError("Inconsistent development selection")
    model.load_state_dict({k: torch.from_numpy(data[k]) for k in state}, strict=True)
    stats = {
        "epoch": int(np.argmin(trace)) + 1,
        "trace": trace.tolist(),
        "score": float(data["score"]),
        "inverse_temperature": float(data["inverse_temperature"]),
    }
    return model.eval().requires_grad_(False), stats


def case(arm, index, seed, stamp):
    if (
        arm not in ARMS
        or type(index) is not int
        or index not in range(len(CFG["exponents"]))
        or seed not in SEEDS
    ):
        raise ValueError("Unknown trial")
    path = ROOT / "heads" / f"{arm}.{index}.{seed}.npz"
    return path, stamp | {
        "arm": arm,
        "views": PLAN["views"][ARMS[arm][0]],
        "treatment": ARMS[arm],
        "power": CFG["exponents"][index],
        "seed": seed,
    }


def restore(arm, index, seed, stamp, cfg, panel=None, raw=None):
    path, meta = case(arm, index, seed, stamp)
    if panel is not None and not path.exists() and not path.with_suffix(".json").exists():
        learn(panel, targets(raw, arm, seed), arm, seed, path, meta, cfg)
    model, info = load(path, meta, arm, cfg)
    return model, info | {"seed": seed, "file": digest(path)}


def calibrate(arm, projected, raw, stamp, build, cfg=CFG):
    if len(projected) != len(cfg["exponents"]):
        raise ValueError("Missing training projections")
    groups = []
    for index, values in enumerate(projected):
        panel = prior.prepare(join(values, arm, cfg["rank"]), raw)
        records = []
        for seed in SEEDS:
            model, info = restore(arm, index, seed, stamp, cfg, panel if build else None, raw)
            prior.audit(model, panel, info)
            records.append(info)
        groups.append(records)
    return {"selected": prior.select(groups), "cases": groups}


def training(arm=None, seconds=None):
    if arm is not None and (FIT.exists() or (arm != "fit" and arm not in ARMS)):
        raise ValueError("Invalid training request")
    start = perf_counter()
    design()
    stamp = signature()
    raw = prior.src.development()
    projected, bases, hashes = projections(raw["train"])
    meta = stamp | {"projection": hashes}
    models = {}
    for key in ARMS:
        if arm not in (None, "fit", key):
            continue
        if seconds is not None and perf_counter() - start >= seconds:
            print("Paused", key, flush=True)
            return None
        selected = calibrate(key, projected, raw, meta, arm is not None)
        models[key] = selected
        if arm is not None:
            print(key, selected["selected"], round(perf_counter() - start, 2), flush=True)
    if signature() != stamp:
        raise ValueError("Model inputs changed")
    if arm is not None:
        print("Complete", list(models), flush=True)
        return None
    return {"metadata": meta, "models": models}, bases


def readers(arm, model, stamp, cfg=CFG):
    index = gated.chosen(model)
    outputs = []
    if [x["seed"] for x in model["cases"][index]] != list(SEEDS):
        raise ValueError("Seed order changed")
    for expected in model["cases"][index]:
        net, info = restore(arm, index, expected["seed"], stamp, cfg)
        if info != expected:
            raise ValueError("Changed selected acoustic readout")
        outputs.append((net, info["inverse_temperature"]))
    return outputs


def predict(arm, projected, part, model, stamp, cfg=CFG):
    if len(projected) != len(cfg["exponents"]):
        raise ValueError("Incomplete prediction grid")
    columns = projected[gated.chosen(model)]
    x = torch.from_numpy(join(columns, arm, cfg["rank"]))
    trials = []
    for net, temperature in readers(arm, model, stamp, cfg):
        logits = prior.estimate(net, x, part, temperature)
        trials.append(np.stack([logits[name] for name in cfg["names"]]))
    return np.stack(trials)


def path_for(arm, domain):
    if arm not in ARMS or domain not in DOMAINS:
        raise ValueError("Invalid arm or corpus")
    return ROOT / "predictions" / f"{arm}.{domain}.npz"


def predictions(parts, build=False):
    if set(parts) != set(DOMAINS) or not FIT.is_file() or (build and PRED.exists()):
        raise ValueError("Require a full panel after development selection")
    trained, bases = training()
    if committed(FIT) != trained:
        raise ValueError("Development estimates changed")
    stamp = lineage(parts)
    sources = {}
    arrays = {arm: {} for arm in ARMS}
    for domain in DOMAINS:
        data, source = inputs(domain)
        if source["rows"] != len(parts[domain]["actors"]):
            raise ValueError("Changed speaker order")
        projected = [
            {key: pca.reduce(bases[key], v, power) for key, v in data.items()}
            for power in CFG["exponents"]
        ]
        del data
        sources[domain] = source
        for arm, model in trained["models"].items():
            z = predict(arm, projected, parts[domain], model, trained["metadata"])
            info = stamp | {"domain": domain, "arm": arm, "views": source["hashes"]}
            arrays[arm][domain] = gated.seal(path_for(arm, domain), info, z, build)
        del projected
    if stamp != lineage(parts):
        raise ValueError("Changed speaker trajectory or fit")
    return stamp | {"sources": sources, "arrays": arrays}


def main(command, seconds):
    if command in ARMS or command == "fit":
        if seconds <= 0:
            raise ValueError("Require a positive runtime budget")
        training(command, seconds)
        return
    dev = command in ("freeze", "verify")
    path = FIT if dev else PRED
    result = (
        training()[0] if dev else predictions(prior.src.prior.panel(False), command == "capture")
    )
    if command in ("freeze", "capture"):
        write_once(path, result)
    elif committed(path) != result:
        raise ValueError("Changed acoustic predictions")
    print(command, digest(path), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=[*ARMS, "fit", "freeze", "verify", "capture", "replay"])
    cli.add_argument("--seconds", type=int, default=1200)
    opts = cli.parse_args()
    torch.set_num_threads(1)
    main(opts.command, opts.seconds)
