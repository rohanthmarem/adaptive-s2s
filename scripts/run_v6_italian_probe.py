import argparse
import json
import re
import tempfile
import uuid
from pathlib import Path

import numpy as np

from scripts import v6_italian_data as data
from scripts import v6_italian_predict as predict
from scripts import v6_italian_probe_gpu as worker
from scripts import v6_italian_score as score
from scripts import v6_study_job as remote
from scripts.v6_cache import digest

ROOT = data.ROOT / "probe"
LOCK = data.EXP / "italian_probe_predictions.json"
SPEC = data.SPEC["supervised"]
PROGRAM = "v6_italian_probe_gpu.py"
PARTS = ("train", "dev", "test")
BASES = ("rms_duration", "causal42")


def positions(partition):
    partition = np.asarray(partition)
    if set(partition) != set(PARTS):
        raise ValueError("Incomplete or unknown partition")
    return [np.flatnonzero(partition == s) for s in PARTS]


def authorities(ann):
    train, dev, test = positions(ann.partition)
    if len(set(zip(ann.actors, ann.partition, strict=True))) != len(set(ann.actors)):
        raise ValueError("Speaker overlap")
    seen = np.concatenate((train, dev))
    y = ann.expressed[seen]
    q = ann.distribution[seen]
    worker.targets(y, q)
    return {
        "expressed": y,
        "distribution": q,
        "counts": np.array([len(train), len(dev), len(test)]),
    }


def pack(x, n, partition):
    if (
        n.ndim != 1
        or n.shape != (len(partition),)
        or n.min() <= 0
        or n.dtype.kind not in "iu"
        or n.sum() != len(x)
        or x.ndim != 2
        or x.dtype != np.float16
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid state cache")
    order = np.concatenate(positions(partition))
    start = np.cumsum(n) - n
    return np.concatenate([x[start[i] : start[i] + n[i]] for i in order]), n[order]


def features(name, raw):
    ticks = raw["ticks"]
    if name == "rms_duration":
        energy = raw["energy"]
        if energy.shape != (len(ticks), 2) or energy.min() < 0:
            raise ValueError("Invalid energy summary")
        x, n = np.log(np.maximum(energy, 1e-8)), np.ones_like(ticks)
    elif name == "causal42":
        x, n = raw["frames"], 4 * ticks
        if x.shape != (n.sum(), 42):
            raise ValueError("Invalid causal features")
    elif name in SPEC["models"]:
        x, n = raw["states"], ticks
    else:
        raise ValueError("Unknown representation")
    if not np.isfinite(x).all() or np.abs(x).max() > np.finfo(np.float16).max:
        raise ValueError("Unsafe half precision")
    return x.astype(np.float16, copy=False), n


def read_states(name, files):
    if name in BASES:
        paths = [p for p, _, _ in data.source(files)]
    else:
        paths = [
            p
            for p, _, _, _ in predict.batches(
                name, files, digest(predict.checkpoint(name))
            )
        ]
    arrays, sizes = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as saved:
            x, n = features(name, saved)
        arrays.append(x)
        sizes.append(n)
    return np.concatenate(arrays), np.concatenate(sizes)


def prepare(folder, job):
    with data.archive() as z:
        files = data.order(z)
        checks = {
            stage: score.verified(stage, files)[0] for stage in ("initial", "capacity")
        }
        ann, _ = score.annotations(z, files)
    inputs = {
        PROGRAM: Path(__file__).with_name(PROGRAM),
        data.PLAN.name: data.PLAN,
        "authority.npz": folder / "authority.npz",
    }
    np.savez(inputs["authority.npz"], **authorities(ann))
    widths = {}
    for name in SPEC["models"]:
        x, lengths = pack(*read_states(name, files), ann.partition)
        widths[name] = x.shape[1]
        destination = folder / (name + ".npz")
        np.savez(destination, x=x, lengths=lengths)
        inputs[destination.name] = destination
        del x, lengths
    return inputs, {
        "job": job,
        "code": digest(Path(__file__)),
        "scoring": digest(Path(score.__file__)),
        "predictions": checks,
        "inventory": data.key(files),
        "widths": widths,
        "files": {k: digest(v) for k, v in inputs.items()},
    }


def identifier(job):
    if not re.fullmatch("[0-9a-f]{32}", job):
        raise ValueError("Invalid trial ID")
    return ROOT / job


def result_keys():
    return [
        worker.task_name(label, seed)
        for seed in SPEC["seeds"]
        for label in SPEC["labels"]
    ]


def replay(directory, name, source, counts, targets, receipt):
    import torch

    file = directory / (name + ".npz")
    if (
        digest(file) != receipt["weights_and_scores"]
        or list(receipt["runs"]) != result_keys()
    ):
        raise ValueError("Changed forecasts or missing probes")
    with np.load(source, allow_pickle=False) as packed:
        features = worker.Inputs(packed["x"], packed["lengths"], counts, "cpu")
    model = worker.model(features.width).eval()
    schema = model.state_dict()
    maximum = 0.0
    ties = 0
    with np.load(file, allow_pickle=False) as results:
        expected = {
            key + "." + tag
            for key in result_keys()
            for tag in ["valid", "test", *schema]
        }
        if set(results.files) != expected:
            raise ValueError("Incomplete probe checkpoints")
        for key, row in receipt["runs"].items():
            label, seed = key.split(".")
            valid, test = results[key + ".valid"], results[key + ".test"]
            verification = verify_choice(
                valid, test, targets[label], counts, label, int(seed), SPEC
            )
            if (
                row["order"] != verification["order"]
                or row["epoch"] != verification["epoch"]
                or any(
                    not np.allclose(row[k], verification[k], rtol=1e-10, atol=1e-10)
                    for k in ("accuracy", "loss")
                )
            ):
                raise ValueError("Unverified development selection")
            state = {k: torch.from_numpy(results[key + "." + k]) for k in schema}
            model.load_state_dict(state, strict=True)
            for held, reference in [(False, valid[row["epoch"] - 1]), (True, test)]:
                local = features.evaluate(model, SPEC["batch_size"], test=held)
                if not np.isfinite(local).all():
                    raise ValueError("Nonfinite local replay")
                np.testing.assert_allclose(local, reference, atol=1e-3, rtol=1e-4)
                maximum = max(maximum, float(np.max(np.abs(local - reference))))
                ties += int((local.argmax(1) != reference.argmax(1)).sum())
    return {"max_abs": maximum, "changed_argmax": ties}


def verify_choice(valid, test, target, counts, label, seed, settings):
    import hashlib

    train, dev, n = counts
    if (
        test.shape != (n, 7)
        or not np.isfinite(test).all()
        or valid.shape != (settings["epochs"], dev, 7)
        or target.shape != (train + dev, 7)
        or test.dtype != np.float32
        or valid.dtype != np.float32
    ):
        raise ValueError("Unexpected dev or held shape")
    order = worker.orders(train, seed, settings["epochs"])
    return worker.select(valid, target[train:], label) | {
        "order": hashlib.sha256(order.tobytes()).hexdigest()
    }


def freeze(job):
    import torch

    from scripts.v6_nv_hold import write_once

    torch.set_num_threads(1)
    root = identifier(job)
    request = root / "request.json"
    receipt = root / "receipt.json"
    outcomes = json.loads(receipt.read_bytes())
    reproduced = {}
    with tempfile.TemporaryDirectory() as temp:
        files, manifest = prepare(Path(temp), job)
        if (
            json.loads(request.read_bytes()) != manifest
            or outcomes["job"] != job
            or outcomes["request"] != digest(request)
            or list(outcomes["outputs"]) != SPEC["models"]
        ):
            raise ValueError("Inconsistent GPU run")
        with np.load(files["authority.npz"], allow_pickle=False) as a:
            targets = worker.targets(a["expressed"], a["distribution"])
            counts = a["counts"].tolist()
        for name, row in outcomes["outputs"].items():
            reproduced[name] = replay(
                root, name, files[name + ".npz"], counts, targets, row
            )
            print(name, reproduced[name], flush=True)
    write_once(
        LOCK,
        {
            "request": manifest,
            "receipt": digest(receipt),
            "outcomes": outcomes,
            "replay": reproduced,
        },
    )


def launch(preview):
    if not preview and LOCK.exists():
        raise FileExistsError(LOCK)
    job = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        files, request = prepare(folder, job)
        target = folder / "sandbox" if preview else identifier(job)
        cmd = remote.assemble(
            folder, target, "dense", PROGRAM, files, request, timeout=7200
        )
        print(
            "prepared",
            job,
            cmd.count("--upload"),
            sum(x.stat().st_size for x in files.values()),
            flush=True,
        )
        if not preview:
            remote.execute(cmd)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    operation = cli.add_mutually_exclusive_group(required=True)
    operation.add_argument("--preview", action="store_true")
    operation.add_argument("--freeze")
    operation.add_argument("--launch", action="store_true")
    args = cli.parse_args()
    if args.freeze:
        freeze(args.freeze)
    else:
        launch(args.preview)
