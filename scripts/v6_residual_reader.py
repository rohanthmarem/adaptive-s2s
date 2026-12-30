from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from adaptive_s2s import residual_projection as rp
from scripts import v6_residual_fit as fit
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed
from scripts.v6_speaker_stream import basis

base = fit.base
pool = base.pool
NAMES = fit.NAMES
TAPS = fit.TAPS
ROOT = Path("out/encoder_v6/residual_projection")
FIT = fit.SPEC.with_name("residual_projection_fit.json")
PRED = fit.SPEC.with_name("residual_projection_predictions.json")
POWERS = base.CFG["exponents"]


def signature():
    if sha(
        fit.SPEC
    ) != "7d9c1d135e43e268326710a73b7af4992db00c44534c071a71f7b30e77832258" or any(
        sha(Path(path)) != stamp for path, stamp in fit.PLAN["pins"].items()
    ):
        raise ValueError("Unregistered speech protocol")
    recipe = fit.PLAN["training"]
    base.design()
    if (
        base.ARMS["late"] != NAMES
        or TAPS != NAMES[-3:]
        or list(base.SEEDS) != recipe["seeds"]
        or POWERS != recipe["exponents"]
        or base.CFG["epochs"] != recipe["epochs"]
        or base.CFG["names"] != fit.PLAN["controls"]["histories"]
        or list(base.DOMAINS) != fit.PLAN["evaluation"]["domains"]
        or torch.get_num_threads() != 1
    ):
        raise ValueError("Changed speech features, order or training setup")
    paths = [
        fit.SPEC,
        Path("scripts/v6_residual_reader.py"),
        Path("scripts/v6_residual_fit.py"),
        Path("src/adaptive_s2s/residual_projection.py"),
        Path("scripts/v6_speaker_stream.py"),
    ]
    return {str(p): sha(p) for p in paths}


def frozen():
    record = committed(pool.FIT)
    meta = record["metadata"]
    if meta != base.signature() | {"projection": meta["projection"]}:
        raise ValueError("Changed baseline fit")
    return {
        k: basis(pool.ROOT / "pca" / (k + ".npz"), meta["projection"][k]) for k in NAMES
    }


def scales(rows, bases, mask, kind):
    return {
        k: rp.train_scale(bases[k], rows[k], mask, kind, fit.ARCH["scale_floor"])
        for k in TAPS
    }


def inputs(rows, bases, kind, scale):
    if set(scale) != set(TAPS):
        raise ValueError("Missing acoustic normalizers")
    return torch.from_numpy(
        np.stack([rp.features(bases[k], rows[k], kind, scale[k]) for k in TAPS], axis=1)
    )


def partition(rows, bases, mask, kind, scale, chunk=512):
    width = rows[TAPS[0]].shape[1]

    def extract(keep):
        ids = np.flatnonzero(keep)
        data = torch.empty(len(ids), len(TAPS), width, dtype=torch.float32)
        for at in range(0, len(ids), chunk):
            block = ids[at : at + chunk]
            data[at : at + len(block)] = inputs(
                {k: rows[k][block] for k in TAPS}, bases, kind, scale
            )
        return data

    return extract(mask), extract(~mask)


def project(rows, bases, power):
    return np.concatenate(
        [base.pca.reduce(bases[k], rows[k], power) for k in NAMES], axis=1
    )


def merged(model, bases, kind, power, scale):
    return bases | {
        k: model.update.merge(i, bases[k], kind, power, scale[k])
        for i, k in enumerate(TAPS)
    }


def checkpoint(kind, index, seed):
    if (
        kind not in fit.ARMS
        or index not in range(len(POWERS))
        or seed not in base.SEEDS
    ):
        raise ValueError("Unknown acoustic checkpoint")
    return ROOT / "heads" / f"{kind}.{index}.{seed}.npz"


def restore(meta, kind, index, seed, scale, training=None):
    path = checkpoint(kind, index, seed)
    stamp = {
        "kind": kind,
        "power": POWERS[index],
        "seed": seed,
        "files": meta,
        "scale": scale,
    }
    if (
        training is not None
        and not path.exists()
        and not path.with_suffix(".json").exists()
    ):
        start = monotonic()
        fit.learn(*training, seed, path, stamp)
        print("trained", kind, index, seed, round(monotonic() - start, 3), flush=True)
    model, stats = fit.restore(path, stamp)
    if (
        sum(t.numel() for t in model.update.parameters())
        != fit.ARCH["additional_parameters_training"]
    ):
        raise ValueError("Changed number of trainable projection parameters")
    return model, stats | {"seed": seed, "file": digest(path)}


def replay_dev(model, panel, dev, rows, bases, kind, power, scale, stats):
    explicit = model.update(panel.dev.x, dev)
    first = fit.corrected(panel, explicit)
    fit.prior.audit(model.head, first, stats)
    live = project(rows, merged(model, bases, kind, power, scale), power)
    second = fit.corrected(panel, torch.from_numpy(live))
    alpha = stats["inverse_temperature"]
    y1 = (fit.validate(model.head, first) * alpha).numpy()
    y2 = (fit.validate(model.head, second) * alpha).numpy()
    return fit.parity(explicit.numpy(), live, y1, y2, "development")


def preflight():
    meta = signature()
    raw = fit.prior.src.development()
    mask = raw["train"]
    if (int(mask.sum()), int((~mask).sum())) != (10144, 2530):
        raise ValueError("Unexpected training cohort")
    bases = frozen()
    all_rows = pool.development()
    rows = {k: all_rows.pop(k) for k in NAMES}
    del all_rows
    panels = [fit.prior.prepare(project(rows, bases, p), raw) for p in POWERS]
    old = committed(pool.FIT)
    for index, panel in enumerate(panels):
        for item in old["models"]["late"]["cases"][index]:
            head, stats = base.load(
                "late", index, item["seed"], old["metadata"], base.CFG
            )
            if stats != item:
                raise ValueError("Different anchor head")
            fit.prior.audit(head, panel, stats)
    print("baseline_replayed", len(mask), len(POWERS) * len(base.SEEDS), flush=True)
    return meta, rows, bases, mask, panels


def calibrate(meta, rows, bases, mask, panels, kind, build, limit):
    scale = scales(rows, bases, mask, kind)
    train, dev = partition(rows, bases, mask, kind, scale)
    validation = {k: v[~mask] for k, v in rows.items()}
    groups = []
    for index, panel in enumerate(panels):
        group = []
        for seed in base.SEEDS:
            if build and monotonic() >= limit:
                print("paused", kind, index, seed, flush=True)
                return None
            training = (panel, train, dev) if build else None
            model, stats = restore(meta, kind, index, seed, scale, training)
            check = replay_dev(
                model, panel, dev, validation, bases, kind, POWERS[index], scale, stats
            )
            group.append(stats | {"merge": check})
            print(
                "checked",
                kind,
                index,
                seed,
                stats["epoch"],
                round(stats["score"], 7),
                check["flips"],
                flush=True,
            )
        groups.append(group)
    return {"selected": fit.prior.select(groups), "cases": groups, "scale": scale}


def training(stage, seconds):
    build = stage in (*fit.ARMS, "fit")
    if seconds <= 0 or (build and FIT.exists()):
        raise ValueError("Invalid training request or already sealed")
    limit = monotonic() + seconds
    meta, rows, bases, mask, panels = preflight()
    if stage == "preflight":
        return
    results = {}
    for kind in fit.ARMS:
        if stage in fit.ARMS and stage != kind:
            continue
        record = calibrate(meta, rows, bases, mask, panels, kind, build, limit)
        if record is None:
            return
        results[kind] = record
    if meta != signature():
        raise ValueError("Training inputs changed")
    if build:
        print("complete", list(results), flush=True)
        return
    result = {"metadata": meta, "models": results}
    if stage == "freeze":
        write_once(FIT, result)
    elif stage != "verify" or committed(FIT) != result:
        raise ValueError("Different development results")
    print(stage, digest(FIT), flush=True)


def readers(plan, kind, bases):
    record = plan["models"][kind]
    index = base.chosen(record)
    for stats in record["cases"][index]:
        model, info = restore(
            plan["metadata"], kind, index, stats["seed"], record["scale"]
        )
        if info | {"merge": stats["merge"]} != stats:
            raise ValueError("Changed learned projection")
        live = merged(model, bases, kind, POWERS[index], record["scale"])
        yield model, live, info["inverse_temperature"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "stage", choices=["preflight", "fit", *fit.ARMS, "freeze", "verify"]
    )
    cli.add_argument("--seconds", type=int, default=900)
    args = cli.parse_args()
    torch.set_num_threads(1)
    training(args.stage, args.seconds)
