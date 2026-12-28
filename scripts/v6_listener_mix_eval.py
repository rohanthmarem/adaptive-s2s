from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np

from scripts import run_v6_listener_mix as train
from scripts import v6_listener_mix_subset as held
from scripts import v6_subesco_predict as shared
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

DEPTH = held.SPEC["test_depth"]
FOLDER = held.ROOT / "predictions"
MAINTENANCE = tuple(train.data.SPEC["baseline"])
GROUPS = ("reference", "previous_continued", "previous_wide", "continued", "wide")
NEW = tuple(train.CONFIG["parents"])
SEEDS = tuple(train.CONFIG["base"]["seeds"])
UNSEEDED = ("acoustic", shared.PRIOR.BASE)


def assignments(group):
    if group == "reference":
        return {name: name for name in shared.families(shared.REFERENCE)}
    if group not in GROUPS:
        raise ValueError("Unregistered width")
    if group in NEW:
        names = train.names(group)
    else:
        parent = group.removeprefix("previous_")
        names = [f"{parent}.shared.{seed}" for seed in SEEDS]
    return {name: train.report.expanded(name, DEPTH) for name in names}


def suite():
    expected = set(held.SPEC["baselines"] + held.SPEC["proposed"])
    names = [key for group in GROUPS for key in assignments(group).values()]
    result = {
        model: [model] if model in UNSEEDED else [model + f".{seed}" for seed in SEEDS]
        for model in sorted(expected)
    }
    if sorted(names) != sorted(label for values in result.values() for label in values):
        raise ValueError("Incorrect frozen comparison")
    return result


def origin(group):
    if group in NEW:
        return train.sources(group)
    return shared.sources(group.removeprefix("previous_"))


def create(group, source, files):
    root, runs = files
    if group == "reference":
        if source == "acoustic":
            predict = shared.baselines()
            return lambda raw: predict(raw)["pitch_rms_duration_dev_linear"]
        function = shared.predict_one(source, shared.REFERENCE, root, runs)
        return lambda raw: function(raw)[source]
    net, calibration = train.report.load(root, source, runs[source])
    return lambda raw: shared.PRIOR.forecast(net, calibration[DEPTH], raw)


def dependencies():
    files = (
        held.INPUTS,
        train.report.inputs.LOCK,
        shared.PRIOR.train.DEV,
        *(train.prior.lock(p) for p in NEW),
        Path(__file__),
        Path(shared.__file__),
        Path(shared.PRIOR.__file__),
        Path(train.report.__file__),
        Path(train.report.inputs.__file__),
        Path("scripts/v6_evaluate.py"),
        Path("scripts/v6_italian_predict.py"),
        Path("src/adaptive_s2s/affect_exits.py"),
        Path("src/adaptive_s2s/streaming_affect.py"),
        Path("src/adaptive_s2s/affect_depth.py"),
        Path("src/adaptive_s2s/wider_affect.py"),
    )
    return held.dependencies() | {str(p): digest(p) for p in files}


def cases(group, blocks, panel, code):
    for source, name in assignments(group).items():
        inherited = group == "reference"
        for b in blocks:
            stamp = {"study": code, "condition": name, "sha": b["sha"]}
            yield (
                source,
                name,
                b["language"],
                b["n"],
                FOLDER / name / b["file"],
                stamp,
                b,
                inherited,
            )
        if group in NEW:
            for domain in MAINTENANCE:
                stamp = {"study": code, "condition": name, "sha": panel[domain]["sha"]}
                path = FOLDER / name / f"{domain}.npz"
                yield (
                    source,
                    name,
                    domain,
                    train.report.inputs.COUNTS[domain],
                    path,
                    stamp,
                    None,
                    False,
                )


def validate(values, n, language):
    if language in held.LANGUAGES:
        shared.pack(["seven"], {"seven": values}, n)
    elif language in MAINTENANCE:
        shared.PRIOR.validate(values, n)
    else:
        raise ValueError("Unexpected task")


def predict(group, seconds):
    if (
        group not in GROUPS
        or not math.isfinite(seconds)
        or seconds <= 0
        or any(p.exists() for p in (held.PREDICTIONS, held.AUDIT, held.RESULT))
    ):
        raise ValueError("Closed or invalid capture request")
    start = time.monotonic()
    suite()
    held.require_seals()
    blocks = held.manifest()
    panel = committed(train.report.inputs.LOCK)
    root = origin(group)
    code = dependencies()
    last = predictor = None
    count = 0
    for source, name, language, n, path, key, b, inherited in cases(group, blocks, panel, code):
        if cached(path, key):
            continue
        if time.monotonic() - start >= seconds:
            print("partial", group, count, flush=True)
            return
        if last != source:
            del predictor
            predictor = create(group, source, root)
            last = source
        raw = held.bank(b) if b is not None else train.report.inputs.load(language, panel)
        values = predictor(raw)
        if not inherited and b is not None:
            values = shared.reduce(values, n)
        validate(values, n, language)
        save(path, key, values)
        count += 1
        if count % 30 == 0:
            print(group, count, name, round(time.monotonic() - start, 2), flush=True)
    if code != dependencies():
        raise ValueError("Source drift during prediction")
    print(group, "complete", count, round(time.monotonic() - start, 2))


def inventory():
    held.require_seals()
    blocks = held.manifest()
    panel = committed(train.report.inputs.LOCK)
    code = dependencies()
    for d in MAINTENANCE:
        train.report.inputs.load(d, panel)
    for b in blocks:
        held.bank(b)
    files = {}
    rows = {}
    for group in GROUPS:
        origin(group)
        for _, name, language, n, path, key, _, _ in cases(group, blocks, panel, code):
            if not cached(path, key):
                raise ValueError("Incomplete or modified prediction grid")
            with np.load(path, allow_pickle=False) as z:
                validate(dict(z), n, language)
            item = f"{name}/{path.name}"
            if item in files:
                raise ValueError("Repeated batch")
            files[item] = digest(path)
            row = rows.setdefault(name, {})
            row[language] = row.get(language, 0) + n
    expected = {
        key: {k: sum(b["n"] for b in blocks if b["language"] == k) for k in held.LANGUAGES}
        | (
            {d: train.report.inputs.COUNTS[d] for d in MAINTENANCE}
            if model in held.SPEC["proposed"]
            else {}
        )
        for model, keys in suite().items()
        for key in keys
    }
    if rows != expected:
        raise ValueError("Incorrect prediction denominators")
    return {
        "code": code,
        "files": files,
        "rows": rows,
        "suite": suite(),
        "status": held.DESIGN["status"],
    }


def verified():
    record = committed(held.PREDICTIONS)
    if record != inventory():
        raise ValueError("Archived predictions changed")
    return record


def outputs(name, language, record):
    n = record["rows"][name][language]
    prefix = language + "_" if language in held.LANGUAGES else language + ".npz"
    files = sorted(k for k in record["files"] if k.startswith(name + "/" + prefix))
    values = {"actor": [], "listener": []}
    for file in files:
        path = FOLDER / file
        if digest(path) != record["files"][file]:
            raise ValueError("Unsealed prediction")
        with np.load(path, allow_pickle=False) as z:
            for key, pieces in values.items():
                pieces.append(z[key])
    joined = {k: np.concatenate(v) for k, v in values.items()}
    validate(joined, n, language)
    return joined


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=[*GROUPS, "freeze", "verify"])
    cli.add_argument("--seconds", type=float, default=900)
    args = cli.parse_args()
    if args.action == "freeze":
        result = inventory()
        write_once(held.PREDICTIONS, result)
        print(len(result["rows"]), len(result["files"]))
    elif args.action == "verify":
        print(len(verified()["rows"]))
    else:
        predict(args.action, args.seconds)
