from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from adaptive_s2s import deep_consensus as dc
from scripts import v6_deep_voice_reader as deep
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

SPEC = Path("experiments/encoder_v6/deep_consensus_plan.json")
PLAN = json.loads(SPEC.read_bytes())
CFG = PLAN["training"]
ARMS = PLAN["views"]
KEYS = tuple(dict.fromkeys(k for names in ARMS.values() for k in names))
baseline = deep.baseline
pool = deep.pool
low = baseline.pool
prior = deep.prior
ref = prior.ref
pca = deep.pca
SEEDS = baseline.SEEDS
DOMAINS = baseline.DOMAINS
ROOT = Path("out/encoder_v6/deep_consensus")
FIT = SPEC.with_name("deep_consensus_fit.json")
PRED = SPEC.with_name("deep_consensus_predictions.json")
OUT = SPEC.with_name("deep_consensus_test.json")


def signature():
    if pool.sha(
        SPEC
    ) != "36f1f56303b114d1293790b9eb67f686e69a9f300407e782d0c3117a1659696b" or any(
        pool.sha(Path(path)) != expected for path, expected in PLAN["pins"].items()
    ):
        raise ValueError("Unregistered agreement experiment")
    source = deep.design()
    if (
        list(SEEDS) != CFG["seeds"]
        or list(DOMAINS) != PLAN["data"]["domains"]
        or any(
            CFG[k] != source[k]
            for k in (
                "exponents",
                "epochs",
                "names",
                "hidden",
                "rank",
                "batch",
                "dropout",
                "weight_decay",
                "lr",
                "whole_view_dropout",
                "fusion",
                "auxiliary",
            )
        )
        or any(
            len(keys) != dc.SevenViews.count or keys[:5] != baseline.ARMS["late"]
            for keys in ARMS.values()
        )
        or torch.get_num_threads() != PLAN["execution"]["cpu_threads"]
    ):
        raise ValueError("Changed architecture, seeds or runtime")
    paths = [
        SPEC,
        low.FIT,
        pool.FIT,
        pool.INPUTS,
        low.INPUTS,
        Path("src/adaptive_s2s/deep_consensus.py"),
        Path("scripts/v6_consensus_reader.py"),
        Path("scripts/v6_consensus_score.py"),
        Path("tests/test_v6_consensus_reader.py"),
        Path("tests/test_deep_consensus.py"),
    ]
    return {str(p): pool.sha(p) for p in paths}


def join(views, arm, rank):
    if arm not in ARMS or set(views) != set(KEYS):
        raise ValueError("Unknown set of speech features")
    rows = len(views["small"])
    if not rows or any(
        v.shape != (rows, rank) or v.dtype != np.float32 or not np.isfinite(v).all()
        for v in views.values()
    ):
        raise ValueError("Mismatched speech representations")
    return np.concatenate([views[k] for k in ARMS[arm]], axis=1)


def network(cfg):
    return dc.SevenViews(
        cfg["rank"],
        cfg["hidden"],
        cfg["fusion"],
        cfg["dropout"],
        cfg["whole_view_dropout"],
    )


def risk(joint, individual, target, codes, weight):
    n = dc.SevenViews.count
    if individual.shape != (len(joint), n, 8):
        raise ValueError("Missing individual view")
    per_view = ref.row_loss(
        individual.flatten(0, 1),
        target.repeat_interleave(n, 0),
        codes.repeat_interleave(n),
    ).reshape(-1, n)
    return ref.row_loss(joint, target, codes) + weight * per_view.mean(1)


def learn(data, seed, arm, path, meta, cfg=CFG):
    if arm not in ARMS:
        raise ValueError("Unregistered treatment")
    if path.exists() or path.with_suffix(".json").exists():
        raise ValueError("Checkpoint already exists")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    tr, dev = data.train, data.dev
    model = network(cfg)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    reference = prior.references(data)
    ids = dc.groups(tr.codes.numpy(), tr.actor)
    speaker = torch.from_numpy(ids)
    controls = np.random.default_rng(seed + 890000)
    contrast = cfg["contrast"]
    losses = []
    for epoch in range(cfg["epochs"]):
        votes = (
            tr.target[dc.permutation(ids, controls)] if arm == "permuted" else tr.target
        )
        history = ref.schedules(tr.codes.numpy(), tr.actor, [seed + epoch * 100003])[0]
        recent = ref.augment(tr.x, history, rng.random(len(tr.x)))
        order = torch.from_numpy(rng.permutation(len(tr.x)))
        model.train()
        for idx in order.split(cfg["batch"]):
            optimizer.zero_grad(set_to_none=True)
            output, views, hidden = model.training_output(tr.x[idx], recent[idx])
            loss = risk(output, views, tr.target[idx], tr.codes[idx], cfg["auxiliary"])
            if arm != "plain":
                loss = loss + contrast["multiplier"] * dc.agreement(
                    hidden,
                    votes[idx],
                    tr.codes[idx],
                    speaker[idx],
                    contrast["temperature"],
                )
            (tr.weights[idx] * len(tr.x) * loss).mean().backward()
            optimizer.step()
        predictions = prior.validation(model, dev.x, reference)
        value = ref.cost(predictions, dev)
        if not np.isfinite(value):
            raise ValueError("Nonfinite development loss")
        if not losses or value < min(losses):
            state = {
                k: p.detach().cpu().numpy().copy()
                for k, p in model.state_dict().items()
            }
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


def reload(path, meta, cfg=CFG):
    data = prior.bank.block(path, meta, False)
    model = network(cfg)
    state = model.state_dict()
    if set(data) != set(state) | {"score", "trace", "inverse_temperature"} or any(
        v.dtype.kind != "f" or not np.isfinite(v).all() for v in data.values()
    ):
        raise ValueError("Invalid checkpoint contents")
    if any(
        data[k].shape != v.shape or data[k].dtype != np.float32
        for k, v in state.items()
    ):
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


def features(split):
    raw, source = pool.combine(split)
    head = (
        committed(pool.INPUTS)
        if split == pool.DEV
        else committed(pool.PRED)["sources"][split]
    )
    lower = (
        committed(low.INPUTS)
        if split == pool.DEV
        else committed(low.PRED)["sources"][split]
    )
    if source != head:
        raise ValueError("Changed deep features")
    values = {k: raw[k] for k in KEYS if k != "wf12"}
    del raw
    middle, files = low.collect(split, "wf")
    hashes = {k: lower["hashes"][k] for k in ("wf8", "wf12", "wf16")}
    if files != lower["parts"]["wf"] or any(
        low.audio.src.array_hash(middle[k]) != stamp for k, stamp in hashes.items()
    ):
        raise ValueError("Changed middle layer features")
    if any(source["hashes"][k] != stamp for k, stamp in hashes.items() if k != "wf12"):
        raise ValueError("Different lower layers in the two frozen encoders")
    values["wf12"] = middle["wf12"]
    return values, {
        "hashes": {k: (source["hashes"] | hashes)[k] for k in KEYS},
        "rows": source["rows"],
    }


def project(raw):
    train = raw["train"]
    data = PLAN["data"]
    if (int(train.sum()), int((~train).sum())) != (data["train"], data["development"]):
        raise ValueError("Changed split")
    values, _ = features(pool.DEV)
    owners = [(low, baseline.signature()), (pool, deep.signature())]
    fitted = [committed(module.FIT) for module, _ in owners]
    powers = CFG["exponents"]
    outputs = [{} for _ in powers]
    bases = {}
    hashes = {}
    for name in KEYS:
        which = int(name not in low.WIDTHS)
        module, stamp = owners[which]
        path = module.ROOT / "pca" / f"{name}.npz"
        x = values.pop(name)
        basis, checksum = pca.basis(
            path, x, train, stamp | {"view": name}, False, CFG["rank"]
        )
        if checksum != fitted[which]["metadata"]["projection"][name]:
            raise ValueError("Changed training projection")
        bases[name] = basis
        hashes[name] = checksum
        for power, group in zip(powers, outputs, strict=True):
            group[name] = pca.reduce(basis, x, power)
        del x
    return outputs, bases, hashes


def replay_baselines(projected, raw):
    for module, arm, load in [
        (baseline, "late", baseline.load),
        (deep, "pair", deep.restore),
    ]:
        frozen = committed(module.pool.FIT)
        for i, values in enumerate(projected):
            matrix = np.concatenate([values[k] for k in module.ARMS[arm]], axis=1)
            panel = prior.prepare(matrix, raw)
            group = frozen["models"][arm]["cases"][i]
            if [stats["seed"] for stats in group] != list(SEEDS):
                raise ValueError("Different baseline seeds")
            for record in group:
                model, stats = load(
                    arm, i, record["seed"], frozen["metadata"], module.CFG
                )
                if stats != record:
                    raise ValueError("Changed comparison head")
                prior.audit(model, panel, stats)
        print("Replayed", arm, len(projected) * len(SEEDS), flush=True)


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
        "views": ARMS[arm],
        "power": CFG["exponents"][index],
        "seed": seed,
    }


def restore(arm, index, seed, stamp, cfg, panel=None):
    path, meta = case(arm, index, seed, stamp)
    if (
        panel is not None
        and not path.exists()
        and not path.with_suffix(".json").exists()
    ):
        learn(panel, seed, arm, path, meta, cfg)
    model, info = reload(path, meta, cfg)
    return model, info | {"seed": seed, "file": digest(path)}


def calibrate(arm, projected, raw, stamp, build, cfg=CFG):
    if len(projected) != len(cfg["exponents"]):
        raise ValueError("Missing training projections")
    groups = []
    for index, values in enumerate(projected):
        panel = prior.prepare(join(values, arm, cfg["rank"]), raw)
        records = []
        for seed in SEEDS:
            model, info = restore(
                arm, index, seed, stamp, cfg, panel if build else None
            )
            prior.audit(model, panel, info)
            records.append(info)
        groups.append(records)
    return {"selected": prior.select(groups), "cases": groups}


def training(arm=None, seconds=None):
    if arm is not None and (FIT.exists() or arm not in ["fit", "preflight", *ARMS]):
        raise ValueError("Invalid training request")
    start = perf_counter()
    stamp = signature()
    raw = prior.src.development()
    projected, bases, hashes = project(raw)
    if arm == "preflight":
        replay_baselines(projected, raw)
        if stamp != signature():
            raise ValueError("Changed input files")
        return None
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
            print(
                key, selected["selected"], round(perf_counter() - start, 2), flush=True
            )
    if signature() != stamp:
        raise ValueError("Model inputs changed")
    if arm is not None:
        print("Complete", list(models), flush=True)
        return None
    return {"metadata": meta, "models": models}, bases


def readers(arm, model, stamp, cfg=CFG):
    index = baseline.chosen(model)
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
    columns = projected[baseline.chosen(model)]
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
    expected = deep.lineage.deep(parts, pool.sha(pool.FIT))
    stamp = deep.lineage.successor(
        expected, committed(pool.PRED), pool.sha(FIT), pool.sha(pool.PRED)
    )
    sources = {}
    arrays = {arm: {} for arm in ARMS}
    for domain in DOMAINS:
        data, source = features(domain)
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
            arrays[arm][domain] = baseline.seal(path_for(arm, domain), info, z, build)
        del projected
    return stamp | {"sources": sources, "arrays": arrays}


def main(command, seconds):
    if command in ARMS or command in ("preflight", "fit"):
        if not 0 < seconds <= 900:
            raise ValueError("Require a positive runtime budget")
        training(command, seconds)
        return
    dev = command in ("freeze", "verify")
    path = FIT if dev else PRED
    result = (
        training()[0]
        if dev
        else predictions(prior.src.prior.panel(False), command == "capture")
    )
    if command in ("freeze", "capture"):
        write_once(path, result)
    elif committed(path) != result:
        raise ValueError("Changed acoustic predictions")
    print(command, digest(path), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "command",
        choices=[*ARMS, "preflight", "fit", "freeze", "verify", "capture", "replay"],
    )
    cli.add_argument("--seconds", type=int, default=855)
    opts = cli.parse_args()
    torch.set_num_threads(1)
    main(opts.command, opts.seconds)
