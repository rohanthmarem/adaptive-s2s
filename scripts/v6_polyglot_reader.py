from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from scripts import v6_polyglot_mix as mix
from scripts import v6_polyglot_pool as pool
from scripts.v6_cache import digest

SOURCE = Path("scripts/v6_polyglot_reader.py")


def provider(split, inputs):
    if inputs.get("split") != split:
        raise ValueError("Different feature partition")
    if set(inputs) == {"pins", "split", "torch", "numpy", "reference"}:
        return pool
    from scripts import v6_polyglot_bank as bank

    if not bank.accepts(inputs):
        raise ValueError("Unrecognized acoustic feature provider")
    return bank


def registered(stamp=None):
    from scripts.v6_rav_ratings_data import committed

    inputs = committed(pool.INPUTS)["inputs"]
    if stamp is not None and digest(pool.INPUTS) != stamp["reader"][str(pool.INPUTS)]:
        raise ValueError("Development feature receipt changed")
    return provider(pool.DEV, inputs)


def shared(source, parent):
    if parent != source | {"projection": parent["projection"]}:
        raise ValueError("Projection lineage changed")
    return parent["projection"]


def projections(features, train, stamp, build, root, original, previous, rank, fit):
    if set(features) != set(pool.NAMES):
        raise ValueError("Incomplete feature panel")
    bases = {}
    records = {}
    for key in pool.NAMES:
        reused = key in pool.SHARED
        path = (root if reused else pool.ROOT) / "pca" / (key + ".npz")
        meta = (original if reused else stamp) | {"view": key}
        bases[key], records[key] = fit(path, features[key], train, meta, build and not reused, rank)
        if reused and records[key] != previous[key]:
            raise ValueError("Shared basis changed")
    return bases, records


def reduce(views, bases, base):
    if set(views) != set(bases) or set(views) != set(pool.NAMES):
        raise ValueError("Mismatched views and projections")
    powers = base.CFG["exponents"]
    results = [{} for _ in powers]
    for key in pool.NAMES:
        x = views.pop(key)
        for target, power in zip(results, powers, strict=True):
            target[key] = base.pca.reduce(bases[key], x, power)
    return results


def restore(prior, arm, index, seed, stamp, cfg, training=None):
    if arm not in mix.ARMS or type(index) is not int or index not in range(len(cfg["exponents"])):
        raise ValueError("Unknown multilingual readout")
    path = pool.ROOT / "heads" / f"{arm}.{index}.{seed}.npz"
    meta = stamp | {
        "arm": arm,
        "views": mix.CONFIG["views"] + mix.ARMS[arm],
        "power": cfg["exponents"][index],
        "seed": seed,
    }
    if training is not None and not path.exists() and not path.with_suffix(".json").exists():
        prior.learn(training, seed, path, meta, cfg)
    model, info = prior.restore(path, meta, cfg)
    return model, info | {"seed": seed, "file": digest(path)}


def calibrate(base, arm, mapped, raw, stamp, build):
    trials = []
    cfg = base.CFG
    for index, bank in enumerate(mapped):
        dataset = base.prior.prepare(mix.join(bank, arm, cfg["rank"]), raw)
        cases = []
        for seed in base.SEEDS:
            model, info = restore(
                base.prior, arm, index, seed, stamp, cfg, dataset if build else None
            )
            base.prior.audit(model, dataset, info)
            cases.append(info)
        trials.append(cases)
    return {"cases": trials, "selected": base.prior.select(trials)}


def signature(base):
    from scripts.v6_prosem import committed as sha

    plan, _ = pool.inputs.guard()
    if plan != mix.PLAN or base.design() != base.CFG:
        raise ValueError("Changed listener protocol")
    mix.validate_design(pool.NAMES, base.CFG["rank"])
    mix.conditions(base.CFG["names"])
    paths = [
        pool.SPEC,
        pool.INPUTS,
        SOURCE,
        Path("scripts/v6_polyglot_pool.py"),
        Path("scripts/v6_polyglot_mix.py"),
        Path("scripts/v6_gated_lineage.py"),
        base.pool.FIT,
    ]
    source = registered()
    if source is not pool:
        paths.extend(source.SOURCES)
    return {"reader": {str(path): sha(path) for path in paths}, "earlier": base.signature()}


def training(base, request=None, seconds=None):
    from scripts.v6_rav_ratings_data import committed

    build = request is not None
    if build and (
        pool.FIT.exists() or request not in (*mix.ARMS, "fit") or not seconds or seconds <= 0
    ):
        raise ValueError("Invalid training request")
    start = monotonic()
    stamp = signature(base)
    raw = base.prior.src.development()
    previous = shared(stamp["earlier"], committed(base.pool.FIT)["metadata"])
    features = registered(stamp).development()
    bases, records = projections(
        features,
        raw["train"],
        stamp,
        build,
        base.pool.ROOT,
        stamp["earlier"],
        previous,
        base.CFG["rank"],
        base.pca.basis,
    )
    stamp = stamp | {"projection": records}
    mapped = reduce(features, bases, base)
    records = {}
    for arm in mix.ARMS:
        if request not in (None, "fit", arm):
            continue
        if build and monotonic() - start >= seconds:
            print("Paused", arm, flush=True)
            return None
        result = calibrate(base, arm, mapped, raw, stamp, build)
        records[arm] = result
        if build:
            print(arm, result["selected"], round(monotonic() - start, 3), flush=True)
    if signature(base) | {"projection": stamp["projection"]} != stamp:
        raise ValueError("Changed training inputs")
    if build:
        print("Complete", list(records), flush=True)
        return None
    return {"metadata": stamp, "models": records}, bases


def predict(base, arm, mapped, part, record, stamp):
    cfg = base.prior.CFG
    if len(mapped) != len(cfg["exponents"]):
        raise ValueError("Incomplete test projections")
    best = base.chosen(record)
    chosen = record["cases"][best]
    if [item["seed"] for item in chosen] != list(base.prior.SEEDS):
        raise ValueError("Mismatched classifier seeds")
    x = torch.from_numpy(mix.join(mapped[best], arm, cfg["rank"]))
    trials = []
    for expected in chosen:
        net, info = restore(base.prior, arm, best, expected["seed"], stamp, cfg)
        if info != expected:
            raise ValueError("Changed readout checkpoint or calibration")
        logits = base.prior.estimate(net, x, part, info["inverse_temperature"])
        trials.append(np.stack([logits[key] for key in cfg["names"]]))
    return np.stack(trials)


def path_for(arm, domain):
    return pool.ROOT / "predictions" / f"{arm}.{domain}.npz"


def predictions(base, parts, build=False):
    from scripts import v6_gated_lineage as lineage
    from scripts.v6_rav_ratings_data import committed

    if set(parts) != set(base.DOMAINS) or not pool.FIT.is_file() or (build and pool.PRED.exists()):
        raise ValueError("Require a complete test split after development selection")
    trained, bases = training(base)
    if committed(pool.FIT) != trained:
        raise ValueError("Unmatched development estimates")
    backend = registered(trained["metadata"])
    stamp = lineage.deep(parts, base.pool.sha(pool.FIT))
    sources = {}
    arrays = {arm: {} for arm in mix.ARMS}
    for domain in base.DOMAINS:
        data, source = backend.combine(domain)
        if provider(domain, source["inputs"]) is not backend:
            raise ValueError("Different development and evaluation feature providers")
        if source["rows"] != len(parts[domain]["actors"]):
            raise ValueError("Changed speaker trajectories")
        mapped = reduce(data, bases, base)
        sources[domain] = source
        for arm, model in trained["models"].items():
            scores = predict(base, arm, mapped, parts[domain], model, trained["metadata"])
            spec = stamp | {"arm": arm, "domain": domain, "views": source["hashes"]}
            if backend is not pool:
                spec |= {"provider": backend.PROVIDER, "export": source["inputs"]["export"]}
            arrays[arm][domain] = base.seal(path_for(arm, domain), spec, scores, build)
        del mapped
    return stamp | {"arrays": arrays, "sources": sources}


def main():
    from scripts import v6_gated_views as base
    from scripts.v6_nv_hold import write_once
    from scripts.v6_rav_ratings_data import committed

    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=[*mix.ARMS, "fit", "freeze", "verify", "capture", "replay"])
    cli.add_argument("--seconds", type=int, default=900)
    args = cli.parse_args()
    pool.parity.native_cpu()
    stage = args.stage
    if stage == "fit" or stage in mix.ARMS:
        training(base, stage, args.seconds)
        return
    if stage in ("freeze", "verify"):
        path = pool.FIT
        result, _ = training(base)
    else:
        path = pool.PRED
        result = predictions(base, base.prior.src.prior.panel(False), stage == "capture")
    if stage in ("freeze", "capture"):
        write_once(path, result)
    elif committed(path) != result:
        raise ValueError("Acoustic estimates changed")
    print(stage, digest(path), flush=True)


if __name__ == "__main__":
    main()
