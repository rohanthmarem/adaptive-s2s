from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import v6_crosswave_persian as transfer
from scripts import v6_gated_score as previous
from scripts import v6_residual_reader as reader
from scripts.v6_cache import digest, save
from scripts.v6_crosswave_reader import permutation as rotation
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

fit = reader.fit
base = reader.base
pool = reader.pool
listen = transfer.listen
data = listen.data
ROOT = reader.ROOT / "predictions"
PRIME = fit.PLAN["evaluation"]["primary"].split(".")[0]
ABLATIONS = tuple(fit.PLAN["controls"]["ablations"])
RESULT = reader.PRED.with_name("residual_projection_test.json")


def intervene(original, folded, donors):
    if (
        original.ndim != 2
        or original.shape != folded.shape
        or donors.dtype.kind not in "iu"
        or not np.array_equal(np.sort(donors), np.arange(len(original)))
        or not np.isfinite(original).all()
        or not np.isfinite(folded).all()
    ):
        raise ValueError("Invalid acoustic donor permutation")
    return {"zero": original, "rotate": original + (folded - original)[donors]}


def interrupted(head, query, actual, histories, alpha):
    x = torch.from_numpy(query)
    return np.stack(
        [
            (
                head(x, torch.from_numpy(fit.ref.features.reference(actual, h)))[0]
                * alpha
            ).numpy()
            for h in histories
        ]
    )


def save_check(path, stamp, z, build):
    if (
        z.ndim != 4
        or z.shape[0] != len(base.SEEDS)
        or z.shape[-1] != 8
        or not z.size
        or z.dtype != np.float32
        or not np.isfinite(z).all()
    ):
        raise ValueError("Bad intervention logits")
    item = pool.audio.block(path, stamp, build)
    if item is None:
        save(path, stamp, {"logits": z})
        item = pool.audio.block(path, stamp, False)
    if (
        set(item) != {"logits"}
        or item["logits"].dtype != z.dtype
        or not np.array_equal(item["logits"], z)
    ):
        raise ValueError("Changed intervention prediction")
    return {"sha": digest(path), "shape": list(z.shape)}


def path_for(domain, name):
    if domain not in (*base.DOMAINS, "persian") or name not in (*fit.ARMS, *ABLATIONS):
        raise ValueError("Unknown acoustic condition")
    return ROOT / f"{domain}.{name}.npz"


def predictions(head, x, part, alpha):
    scores = fit.prior.estimate(head, torch.from_numpy(x), part, alpha)
    return np.stack([scores[k] for k in base.CFG["names"]])


def apply(plan, kind, bases, rows, part, donors):
    record = plan["models"][kind]
    power = reader.POWERS[base.chosen(record)]
    x0 = reader.project(rows, bases, power)
    extra = reader.inputs(rows, bases, kind, record["scale"])
    outputs = {kind: []}
    checks = []
    for model, live, alpha in reader.readers(plan, kind, bases):
        actual = reader.project(rows, live, power)
        explicit = model.update(torch.from_numpy(x0), extra).numpy()
        a = predictions(model.head, explicit, part, alpha)
        z = predictions(model.head, actual, part, alpha)
        checks.append(fit.parity(explicit, actual, a, z, "held"))
        outputs[kind].append(z)
        if kind == PRIME and donors is not None:
            for label, query in intervene(x0, actual, donors).items():
                test = interrupted(model.head, query, actual, part["self"], alpha)
                outputs.setdefault(label, []).append(test)
    return {k: np.stack(v) for k, v in outputs.items()}, checks


def anchor(bases, rows, part, expected):
    old = committed(pool.FIT)
    record = old["models"]["late"]
    power = reader.POWERS[base.chosen(record)]
    x = reader.project(rows, bases, power)
    z = np.stack(
        [
            predictions(head, x, part, alpha)
            for head, alpha in base.readers("late", record, old["metadata"])
        ]
    )
    if not np.array_equal(z, expected):
        raise ValueError("Different baseline projections, histories or speaker order")


def persian():
    manifest, parts = transfer.source()
    dataset = committed(data.SPEECH)
    locked = committed(data.PRED)
    if (
        dataset["source"] != digest(data.MANIFEST)
        or dataset["rows"] != data.N
        or locked["inputs"] != listen.marker()
        or locked["shape"] != [3, 4, 8, data.N, 8]
    ):
        raise ValueError("Changed Persian source or model")
    groups = {}
    for name in listen.features.GROUPS:
        groups[name], seal = listen.features.collect(
            name, parts, manifest, materialize=True
        )
        if seal != dataset["groups"][name]:
            raise ValueError("Changed Persian feature blocks")
    part = transfer.schedule(manifest)
    arrays = listen.transfer.join(
        groups["old"], {k: groups[k] for k in listen.transfer.pool.TAPS}, data.N
    )
    old = listen.read("late", locked["inputs"], locked["arrays"]["late"])
    indices = [listen.legacy.CONTROLS.index(k) for k in base.CFG["names"]]
    return arrays, part, old[:, indices]


def lineage(population, old, record, trained, baseline):
    stamp = population | {"fit": trained, "baseline": baseline}
    if any(old[k] != v for k, v in population.items()) or any(
        record[k] != v for k, v in stamp.items()
    ):
        raise ValueError("Different reference features, speakers or trained model")


def panels():
    record = committed(pool.PRED)
    parts = base.prior.src.prior.panel(False)
    population = pool.existing.study.ref.inputs(parts)
    lineage(
        population,
        committed(pool.existing.PRED),
        record,
        reader.sha(pool.FIT),
        reader.sha(pool.existing.PRED),
    )
    if set(parts) != set(base.DOMAINS):
        raise ValueError("Different held speakers")
    for domain in base.DOMAINS:
        rows, source = pool.combine(domain)
        if (
            source != record["sources"][domain]
            or len(parts[domain]["actors"]) != source["rows"]
        ):
            raise ValueError("Different acoustic views")
        old = previous.load(
            base.path_for("late", domain), record["arrays"]["late"][domain]
        )
        yield domain, rows, parts[domain], old
    yield "persian", *persian()


def receipt():
    paths = [
        reader.FIT,
        pool.PRED,
        data.PRED,
        data.SPEECH,
        Path("scripts/v6_residual_capture.py"),
        Path("scripts/v6_residual_score.py"),
        Path("scripts/v6_crosswave_reader.py"),
        Path("scripts/v6_crosswave_persian.py"),
    ]
    return {str(k): reader.sha(k) for k in paths}


@torch.inference_mode()
def capture(build):
    if build and (reader.PRED.exists() or RESULT.exists()):
        raise ValueError("Prediction packet already recorded")
    stamp = receipt()
    plan = committed(reader.FIT)
    if plan["metadata"] != reader.signature() or set(plan["models"]) != set(fit.ARMS):
        raise ValueError("Changed speech training")
    bases = reader.frozen()
    packets = {}
    for domain, arrays, part, old in panels():
        rows = {k: arrays[k] for k in reader.NAMES}
        anchor(bases, rows, part, old)
        donors, single = (
            (None, None) if domain == "persian" else rotation(part["actors"])
        )
        outputs = {}
        merges = {}
        for kind in fit.ARMS:
            logits, merges[kind] = apply(plan, kind, bases, rows, part, donors)
            for name, z in logits.items():
                meta = {"stamp": stamp, "domain": domain, "arm": name}
                if name in ABLATIONS:
                    outputs[name] = save_check(path_for(domain, name), meta, z, build)
                else:
                    if z.shape != old.shape:
                        raise ValueError("Changed listener prediction axes")
                    if domain == "persian":
                        listen.audit(
                            listen.legacy.arrange(z, base.CFG["names"], data.N), part
                        )
                    outputs[name] = base.seal(path_for(domain, name), meta, z, build)
        if set(outputs) != set(fit.ARMS).union(ABLATIONS if donors is not None else ()):
            raise ValueError("Missing acoustic outputs")
        packets[domain] = {"arrays": outputs, "checks": merges, "singletons": single}
        print("checked", domain, len(part["actors"]), len(outputs), flush=True)
    if receipt() != stamp or set(packets) != {*base.DOMAINS, "persian"}:
        raise ValueError("Incomplete panel or sources changed")
    return {"inputs": stamp, "panels": packets}


def main(stage):
    value = capture(stage == "capture")
    if stage == "capture":
        write_once(reader.PRED, value)
    elif committed(reader.PRED) != value:
        raise ValueError("Changed predictions")
    print(stage, digest(reader.PRED))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["capture", "replay"])
    torch.set_num_threads(1)
    main(parser.parse_args().stage)
