import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from scripts import v6_scope_source as source
from scripts import v6_scope_speech as speech
from scripts import v6_scope_train as train
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as signature
from scripts.v6_rav_ratings_data import committed

OUTPUT = source.PLAN.with_name("scope_cues.json")


def check(values, valid):
    if (
        valid.ndim != 1
        or not len(valid)
        or valid.dtype != bool
        or values.shape != (len(valid), 5)
        or values.dtype != np.float32
        or not np.isfinite(values).all()
        or np.max(np.abs(values)) > 6
        or np.any(values[~valid] != 0)
    ):
        raise ValueError("Invalid acoustic emphasis evidence")


def controls(words, values):
    check(values, np.ones(len(words), bool))
    groups = defaultdict(list)
    for index, (first, _) in enumerate(words):
        if len(first) != 5:
            raise ValueError("Missing first sentence position")
        groups[first].append(index)
    wrong = np.empty_like(values)
    for group in groups.values():
        wrong[group] = np.roll(values[group], 1, axis=0)
    return {
        "muted": np.zeros_like(values),
        "text": np.zeros_like(values),
        "shuffled": wrong,
        "swap": values[:, [0, 1, 2, 4, 3]],
        "reversed": values[:, ::-1].copy(),
    }


def evidence(part):
    valid = speech.read(part, "base")["valid"]
    keys = source.transcript(part)
    if valid.shape != (len(keys),):
        raise ValueError("Invalid number of acoustic inputs")
    data = {}
    for arm in speech.ARMS:
        x, n, observed = train.measurements(part, arm)
        if not np.array_equal(valid, observed) or n.shape != valid.shape or np.any(n != 5):
            raise ValueError("Different premise layout or recording coverage")
        data[arm] = (
            train.predict(train.verified(arm), x, n, observed).reshape(-1, 5).astype(np.float32)
        )
        check(data[arm], valid)
    comparison = controls(keys, data["wide_delta"])
    for v in comparison.values():
        v[~valid] = 0
        check(v, valid)
    return data | comparison | {"valid": valid}


def file(part):
    if part not in source.COHORTS:
        raise ValueError("Unknown audio panel")
    return speech.HOME / "cues" / f"{part}.npz"


def meta(part):
    files = [speech.path(part, arm) for arm in ("base", *speech.LAYERS)]
    return {
        "reader": signature(Path("scripts/v6_scope_cues.py")),
        "part": part,
        "protocol": source.pin(),
        "panel": signature(source.PANEL),
        "heads": signature(train.FIT),
        "features": {p.stem: digest(p) for p in files},
    }


def load(part):
    path = file(part)
    if path.is_symlink() or not cached(path, meta(part)):
        raise ValueError("Altered acoustic evidence")
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def sealed(part):
    receipt = committed(OUTPUT)[part]
    if receipt["digest"] != digest(file(part)) or receipt["inputs"] != meta(part):
        raise ValueError("Unsealed audio evidence")
    return load(part)


def run(freeze):
    source.verified()
    result = {}
    for part in source.COHORTS:
        values = evidence(part)
        path = file(part)
        stamp = meta(part)
        if (
            freeze
            and not path.exists()
            and not path.with_suffix(".json").exists()
            and not OUTPUT.exists()
        ):
            save(path, stamp, values)
        stored = load(part)
        if values.keys() != stored.keys() or any(
            stored[k].dtype != v.dtype or not np.array_equal(stored[k], v)
            for k, v in values.items()
        ):
            raise ValueError("Changed calibrated word inputs")
        valid = values["valid"]
        changed = np.any(values["shuffled"] != values["wide_delta"], axis=1)
        result[part] = {
            "inputs": stamp,
            "digest": digest(path),
            "rows": len(valid),
            "valid": int(valid.sum()),
            "arms": sorted(set(values) - {"valid"}),
            "different_after_shuffle": int(changed.sum()),
        }
        print(part, len(valid), int(valid.sum()), int(changed.sum()), flush=True)
    if freeze:
        write_once(OUTPUT, result)
    elif committed(OUTPUT) != result:
        raise ValueError("Changed evidence receipt")
    print(digest(OUTPUT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("freeze", "verify"))
    torch.set_num_threads(1)
    run(parser.parse_args().mode == "freeze")
