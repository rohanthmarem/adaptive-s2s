from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts import v6_gated_pca as pca
from scripts import v6_speaker_views as prior
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

pool = pca.pool
CFG = pca.CFG
SEEDS = prior.SEEDS
ARMS = pool.PLAN["views"]
DOMAINS = pool.audio.DOMAINS


def design():
    plan = pool.protocol()
    if (
        CFG != prior.CFG
        or len(SEEDS) != len(set(SEEDS))
        or len(SEEDS) != 3
        or plan["controls"] != CFG["names"][1:]
        or CFG["names"][0] != "self"
        or CFG["exponents"] != [0, 0.25]
        or CFG["epochs"] != CFG["full_validation_epochs"]
        or set(ARMS) != {"gated", "raw", "shallow", "late", "project", "isolated", "hybrid"}
    ):
        raise ValueError("Unregistered speech training")
    return CFG


def signature():
    paths = [
        Path("scripts/v6_gated_views.py"),
        Path("scripts/v6_gated_pool.py"),
        Path("scripts/v6_gated_pca.py"),
        Path("scripts/v6_speaker_views.py"),
        Path("src/adaptive_s2s/speaker_views.py"),
        pool.SPEC,
        pool.INPUTS,
    ]
    return {"files": {str(path): pool.sha(path) for path in paths}, "prior": prior.signature()}


def case(arm, index, seed, stamp):
    if arm not in ARMS or index not in range(len(CFG["exponents"])) or seed not in SEEDS:
        raise ValueError("Unknown WavLM view selection")
    return pool.ROOT / "heads" / f"{arm}.{index}.{seed}.npz", stamp | {
        "arm": arm,
        "views": ARMS[arm],
        "power": CFG["exponents"][index],
        "seed": seed,
    }


def load(arm, index, seed, stamp, cfg, train=None):
    path, meta = case(arm, index, seed, stamp)
    if train is not None and not path.exists() and not path.with_suffix(".json").exists():
        start = perf_counter()
        prior.learn(train, seed, path, meta, cfg)
        print(arm, index, seed, "fit", round(perf_counter() - start, 2), flush=True)
    net, info = prior.restore(path, meta, cfg)
    return net, info | {"seed": seed, "file": digest(path)}


def calibrate(arm, projected, raw, stamp, build, cfg=CFG):
    groups = []
    for index, views in enumerate(projected):
        panel = prior.prepare(pca.join(views, arm, cfg["rank"]), raw)
        group = []
        for seed in SEEDS:
            model, info = load(arm, index, seed, stamp, cfg, panel if build else None)
            prior.audit(model, panel, info)
            group.append(info)
        if build:
            print(arm, index, [round(d["score"], 6) for d in group], flush=True)
        groups.append(group)
    return {"selected": prior.select(groups), "cases": groups}


def training(arm=None):
    if arm is not None and (pool.FIT.exists() or arm not in ARMS):
        raise ValueError("Invalid training or already frozen")
    design()
    stamp = signature()
    raw = prior.src.development()
    projected, bases, records = pca.development(raw["train"], stamp, arm is not None)
    meta = stamp | {"projection": records}
    if arm is not None:
        info = calibrate(arm, projected, raw, meta, True)
        print(arm, "selected", info["selected"], flush=True)
        return
    models = {key: calibrate(key, projected, raw, meta, False) for key in ARMS}
    if stamp != signature():
        raise ValueError("Changed training files")
    return {"metadata": meta, "models": models}, bases


def chosen(record):
    groups = record["cases"]
    if any(type(v["score"]) not in (int, float) for cases in groups for v in cases):
        raise ValueError("Bad model score")
    selected = prior.select(groups)
    if selected != record["selected"]:
        raise ValueError("Projection choice differs")
    return selected


def readers(arm, record, meta, cfg=CFG):
    index = chosen(record)
    result = []
    for expected in record["cases"][index]:
        model, info = load(arm, index, expected["seed"], meta, cfg)
        if info != expected:
            raise ValueError("Changed readout or calibration")
        result.append((model, info["inverse_temperature"]))
    return result


def predict(arm, projected, part, record, meta, cfg=CFG):
    if len(projected) != len(cfg["exponents"]):
        raise ValueError("Incomplete projection grid")
    x = torch.from_numpy(pca.join(projected[chosen(record)], arm, cfg["rank"]))
    trials = []
    for model, alpha in readers(arm, record, meta, cfg):
        scores = prior.estimate(model, x, part, alpha)
        trials.append(np.stack([scores[key] for key in cfg["names"]]))
    return np.stack(trials)


def path_for(arm, domain):
    if arm not in ARMS or domain not in DOMAINS:
        raise ValueError("Unknown model or test split")
    return pool.ROOT / "prediction" / f"{arm}.{domain}.npz"


def seal(path, stamp, predictions, build):
    z = predictions
    if (
        z.ndim != 5
        or z.shape[:2] != (len(SEEDS), len(CFG["names"]))
        or z.shape[-1] != 8
        or z.dtype != np.float32
        or not z.size
        or not np.isfinite(z).all()
    ):
        raise ValueError("Incomplete prediction axes")
    item = pool.audio.block(path, stamp, build)
    if item is None:
        save(path, stamp, {"logits": z})
        item = pool.audio.block(path, stamp, False)
    if (
        set(item) != {"logits"}
        or item["logits"].dtype != z.dtype
        or not np.array_equal(item["logits"], z)
    ):
        raise ValueError("Speaker comparison changed")
    return {"sha": digest(path), "shape": list(z.shape)}


def predictions(parts, build=False):
    if not pool.FIT.is_file() or set(parts) != set(DOMAINS) or (build and pool.PRED.exists()):
        raise ValueError("Missing fits or cohorts, or predictions sealed")
    trained, bases = training()
    if committed(pool.FIT) != trained:
        raise ValueError("Changed development selection")
    population = pool.existing.study.ref.inputs(parts)
    old = committed(pool.existing.PRED)
    if any(old[k] != v for k, v in population.items()):
        raise ValueError("Changed cohorts")
    stamp = population | {"fit": pool.sha(pool.FIT), "baseline": pool.sha(pool.existing.PRED)}
    sources = {}
    packets = {arm: {} for arm in ARMS}
    for domain in DOMAINS:
        data, source = pool.combine(domain)
        if (
            source["rows"] != len(parts[domain]["actors"])
            or old["sources"][domain] != source["original"]
        ):
            raise ValueError("Mismatched speaker rows or anchor views")
        projected = pca.transform(data, bases)
        del data
        sources[domain] = source
        for arm, record in trained["models"].items():
            z = predict(arm, projected, parts[domain], record, trained["metadata"])
            details = stamp | {"domain": domain, "arm": arm, "views": source["hashes"]}
            packets[arm][domain] = seal(path_for(arm, domain), details, z, build)
        del projected
    return stamp | {"sources": sources, "arrays": packets}


def main(command):
    if command in ARMS:
        training(command)
        return
    dev = command in ("freeze", "verify")
    path = pool.FIT if dev else pool.PRED
    if dev:
        report = training()[0]
    else:
        pool.require(DOMAINS[0], False)
        report = predictions(prior.src.prior.panel(False), command == "capture")
    if command in ("freeze", "capture"):
        write_once(path, report)
    elif committed(path) != report:
        raise ValueError("Changed WavLM listening results")
    print(command, digest(path), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=[*ARMS, "freeze", "verify", "capture", "replay"])
    torch.set_num_threads(1)
    main(cli.parse_args().command)
