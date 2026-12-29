from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import v6_morgan_score as check
from scripts import v6_persian_pool as features
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

legacy = features.legacy
transfer = features.transfer
data = features.data
ROOT = data.ROOT / "predictions"
HERE = Path("scripts/v6_persian_listen.py")


def names():
    spec = features.specification()["encoding"]
    labels = spec["baselines"] + list(spec["models"])
    if len(set(labels)) != 15 or len(labels) != 15:
        raise ValueError("Duplicate or missing comparison")
    return labels


def path_for(name):
    if name not in names():
        raise ValueError("Unregistered listener")
    return ROOT / f"{name}.npz"


def read(name, meta, expected=None):
    path = path_for(name)
    if path.is_symlink() or (expected is not None and digest(path) != expected):
        raise ValueError("Changed output archive")
    values = transfer.pool.audio.block(path, meta | {"model": name}, False)
    if set(values) != {"logits"}:
        raise ValueError("Unexpected output fields")
    return legacy.arrange(values["logits"], legacy.CONTROLS, data.N)


def record(name, values, meta, build):
    path = path_for(name)
    legacy.arrange(values, legacy.CONTROLS, data.N)
    if build and not path.exists() and not path.with_suffix(".json").exists():
        save(path, meta | {"model": name}, {"logits": values})
    if not np.array_equal(values, read(name, meta)):
        raise ValueError("Changed output after replay")
    return digest(path)


def audit(x, part):
    n = len(part["actors"])
    if part["rounds"].shape != (8, n):
        raise ValueError("Missing prior turn schedule")
    legacy.arrange(x, legacy.CONTROLS, n)
    check.audit(x, part)


def previous(arrays, part):
    pool = legacy.pool
    views = legacy.views
    n = len(part["actors"])
    trained = committed(pool.FIT)
    meta = trained["metadata"]
    if meta != views.signature() | {"projection": meta["projection"]}:
        raise ValueError("Changed earlier training inputs")
    bases = {
        k: legacy.stream.basis(pool.ROOT / "basis" / f"{k}.npz", meta["projection"][k])
        for k in arrays
    }
    for index, power in enumerate(views.CFG["exponents"]):
        selected = [(k, v) for k, v in trained["models"].items() if v["selected"] == index]
        if not selected:
            continue
        projected = views.transform(arrays, bases, power)
        for name, fit in selected:
            x = views.predict(name, projected, part, fit, meta)
            yield "mv_" + name, legacy.arrange(x, legacy.CONTROLS, n)
    source = pool.previous
    small = "guided_medium232"
    model = committed(legacy.bank.src.FIT)[small]
    z = source.ref.compute(arrays["small"], part, small, model)
    yield small, legacy.arrange(z, source.ref.CONDITIONS, n)
    wide = "wide_delta"
    params = committed(source.FIT)[wide]
    y = source.predict(wide, legacy.joined(arrays, wide), part, params)
    yield wide, legacy.arrange(y, source.ref.CONDITIONS, n)


def trials(groups, part):
    if set(groups) != set(features.GROUPS):
        raise ValueError("Incomplete input branches")
    old = groups["old"]
    yield from previous(old, part)
    arrays = transfer.join(old, {k: groups[k] for k in transfer.pool.TAPS}, len(part["actors"]))
    yield from transfer.trials(arrays, part)


def marker():
    return {
        "script": digest(HERE),
        "audit": digest(Path(check.__file__)),
        "records": digest(data.SPEECH),
        "models": {k: features.signature(k) for k in features.GROUPS},
    }


@torch.inference_mode()
def capture(build):
    if build and data.PRED.exists():
        raise ValueError("Already captured")
    meta = marker()
    groups, entries, seal = features.feature_set(True)
    if seal != committed(data.SPEECH):
        raise ValueError("Wrong source features")
    part = data.schedule(entries)
    records = {}
    for name, values in trials(groups, part):
        if name in records:
            raise ValueError("Repeated model")
        audit(values, part)
        records[name] = record(name, values, meta, build)
        print(len(records), name, flush=True)
    if set(records) != set(names()) or marker() != meta:
        raise ValueError("Missing outputs or changed dependencies")
    return {"shape": [3, 4, 8, data.N, 8], "inputs": meta, "arrays": records}


def main(verify):
    result = capture(not verify)
    if verify:
        if result != committed(data.PRED):
            raise ValueError("Changed prediction report")
    else:
        write_once(data.PRED, result)
    print(result["shape"], digest(data.PRED))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    torch.set_num_threads(1)
    main(parser.parse_args().verify)
