from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts import v6_deep_voice_reader as deep
from scripts import v6_gated_lineage as lineage
from scripts import v6_gated_score
from scripts import v6_gated_views as baseline
from scripts import v6_perceived_voice_pool as pool
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

pca = baseline.pca
prior = baseline.prior
CFG = pool.PLAN["selection"]
ARMS = pool.PLAN["views"]
SEEDS = baseline.SEEDS
DOMAINS = baseline.DOMAINS


def design():
    plan = pool.protocol()
    if (
        CFG != baseline.design()
        or CFG != deep.design()
        or set(plan["histories"]) != set(CFG["names"])
        or ARMS["late"] != baseline.ARMS["late"]
        or len(SEEDS) != 3
        or set(pool.WIDTHS) != set().union(*ARMS.values())
    ):
        raise ValueError("Changed speech projection or training policy")
    return CFG


def signature():
    paths = [
        pool.SPEC,
        pool.INPUTS,
        pool.prior.FIT,
        pool.old.FIT,
        lineage.SOURCE,
        Path("scripts/v6_perceived_voice_pool.py"),
        Path("scripts/v6_perceived_voice_reader.py"),
        Path("tests/test_v6_perceived_voice_reader.py"),
        Path("scripts/v6_deep_voice_reader.py"),
        Path("scripts/v6_deep_voice_pool.py"),
    ]
    return {"reader": {str(p): pool.sha(p) for p in paths}, "earlier": deep.signature()}


def join(values, arm, rank):
    if arm not in ARMS or set(values) != set(pool.WIDTHS):
        raise ValueError("Unknown branch or missing acoustic features")
    shape = (len(values["small"]), rank)
    if not shape[0] or any(
        x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all()
        for x in values.values()
    ):
        raise ValueError("Incompatible aligned inputs")
    return np.concatenate([values[key] for key in ARMS[arm]], axis=1)


def project(train, stamp, build, rank=CFG["rank"]):
    sources = {}
    for module in (baseline, deep):
        expected = committed(module.pool.FIT)["metadata"]
        source = module.signature()
        if expected != source | {"projection": expected["projection"]}:
            raise ValueError("Changed source projection configuration")
        sources[module.pool] = (source, expected["projection"])
    data = pool.development()
    powers = CFG["exponents"]
    outputs = [{} for _ in powers]
    bases = {}
    hashes = {}
    for name in pool.WIDTHS:
        x = data.pop(name)
        if name in pool.REUSED:
            owner = pool.old if name == "pair24" else pool.prior
            source, records = sources[owner]
        else:
            owner = pool
            source, records = stamp, None
        path = owner.ROOT / "pca" / f"{name}.npz"
        basis, checksum = pca.basis(
            path, x, train, source | {"view": name}, build and owner is pool, rank
        )
        if records is not None and records.get(name) != checksum:
            raise ValueError(f"Changed ancestor projection {name}")
        bases[name] = basis
        hashes[name] = checksum
        for power, values in zip(powers, outputs, strict=True):
            values[name] = pca.reduce(basis, x, power)
        del x
    return outputs, bases, hashes


def case(arm, index, seed, stamp):
    if (
        arm not in ARMS
        or arm == "late"
        or type(index) is not int
        or index not in range(len(CFG["exponents"]))
        or seed not in SEEDS
    ):
        raise ValueError("Unknown trial")
    path = pool.ROOT / "heads" / f"{arm}.{index}.{seed}.npz"
    return path, stamp | {
        "arm": arm,
        "views": ARMS[arm],
        "power": CFG["exponents"][index],
        "seed": seed,
    }


def restore(arm, index, seed, stamp, cfg, panel=None):
    if arm == "late":
        frozen = committed(pool.prior.FIT)
        return baseline.load(arm, index, seed, frozen["metadata"], cfg)
    path, meta = case(arm, index, seed, stamp)
    if (
        panel is not None
        and not path.exists()
        and not path.with_suffix(".json").exists()
    ):
        prior.learn(panel, seed, path, meta, cfg)
    model, info = prior.restore(path, meta, cfg)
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
    outcome = {"selected": prior.select(groups), "cases": groups}
    if arm == "late" and outcome != committed(pool.prior.FIT)["models"]["late"]:
        raise ValueError("The six original late trials no longer match")
    return outcome


def training(arm=None, seconds=None):
    if arm is not None and (pool.FIT.exists() or (arm != "fit" and arm not in ARMS)):
        raise ValueError("Invalid training request")
    start = perf_counter()
    design()
    stamp = signature()
    raw = prior.src.development()
    mask = raw["train"]
    if (int(mask.sum()), int((~mask).sum())) != (
        pool.PLAN["train"],
        pool.PLAN["development"],
    ):
        raise ValueError("Changed perceptual training panel")
    projected, bases, hashes = project(mask, stamp, arm is not None)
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
    return pool.ROOT / "predictions" / f"{arm}.{domain}.npz"


def verify_late(observed, expected):
    if (
        observed.dtype != np.float32
        or expected.dtype != np.float32
        or observed.ndim != 5
        or observed.shape[:2] != (len(SEEDS), len(CFG["names"]))
        or observed.shape[-1] != 8
        or not observed.size
        or not np.isfinite(observed).all()
        or not np.array_equal(observed, expected)
    ):
        raise ValueError("Changed late control predictions")


def predictions(parts, build=False):
    if (
        set(parts) != set(DOMAINS)
        or not pool.FIT.is_file()
        or (build and pool.PRED.exists())
    ):
        raise ValueError("Require a full panel after development selection")
    trained, bases = training()
    if committed(pool.FIT) != trained:
        raise ValueError("Development estimates changed")
    ancestor = lineage.deep(parts, pool.sha(pool.old.FIT))
    stamp = lineage.successor(
        ancestor, committed(pool.old.PRED), pool.sha(pool.FIT), pool.sha(pool.old.PRED)
    )
    original = committed(pool.prior.PRED)
    if (
        sum(len(part["actors"]) for part in parts.values()) != pool.PLAN["held"]
        or sum(len(set(part["actors"])) for part in parts.values())
        != pool.PLAN["speakers"]
    ):
        raise ValueError("Wrong speech cohort size")
    sources = {}
    arrays = {arm: {} for arm in ARMS}
    for domain in DOMAINS:
        data, source = pool.combine(domain)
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
            if arm == "late":
                reference = v6_gated_score.load(
                    baseline.path_for(arm, domain), original["arrays"][arm][domain]
                )
                verify_late(z, reference)
            info = stamp | {"domain": domain, "arm": arm, "views": source["hashes"]}
            arrays[arm][domain] = baseline.seal(path_for(arm, domain), info, z, build)
        del projected
    return stamp | {"sources": sources, "arrays": arrays}


def main(command, seconds):
    if command in ARMS or command == "fit":
        if seconds <= 0:
            raise ValueError("Require a positive runtime budget")
        training(command, seconds)
        return
    dev = command in ("freeze", "verify")
    path = pool.FIT if dev else pool.PRED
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
        "command", choices=[*ARMS, "fit", "freeze", "verify", "capture", "replay"]
    )
    cli.add_argument("--seconds", type=int, default=1200)
    opts = cli.parse_args()
    torch.set_num_threads(1)
    main(opts.command, opts.seconds)
