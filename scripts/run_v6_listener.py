import argparse
import csv
import io
import json
import math
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.listener_growth import grow
from scripts import v6_italian_data as italian
from scripts import v6_italian_score as table
from scripts import v6_listener_fit as fit
from scripts import v6_rav_ratings_runtime as ratings
from scripts import v6_study_job as remote
from scripts import v6_transfer_data as data
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once

ROOT = data.BASE / "listener_growth"
EXP = italian.EXP
PLAN = EXP / "listener_growth_plan.json"
SPEC = json.loads(PLAN.read_bytes())
DEV = PLAN.with_name("listener_growth_dev.json")
PROGRAM = "v6_listener_fit.py"
CATEGORIES = (0, 1, 2, 3, 4, 5, 7)
SCHEMA = SPEC["sets"]


def assign(files, records):
    speakers = {}
    partition = {}
    labels = {}
    for split in ("train", "dev", "test"):
        for row in records[split]:
            name = row["file_name"]
            if speakers.setdefault(row["actor"], split) != split or name in partition:
                raise ValueError("Overlapping speakers or files")
            partition[name] = split
            if split != "test":
                labels[name] = CATEGORIES[table.CLASSES.index(row["emotion_expressed"])]
    if set(files) != set(partition) or len(files) != len(partition):
        raise ValueError("Unrecognized annotation inventory")
    selected = [name for name in files if partition[name] != "test"]
    return (
        selected,
        [partition[name] == "train" for name in selected],
        [labels[name] for name in selected],
    )


def select(files, ticks, frames, keys):
    if (
        ticks.shape != (len(files),)
        or ticks.min() < 1
        or frames.shape != (int(ticks.sum()) * 4, 42)
    ):
        raise ValueError("Invalid feature layout")
    rows = np.asarray([f in keys for f in files])
    selected = frames[np.repeat(rows, ticks * 4)]
    if not np.isfinite(selected).all():
        raise ValueError("Invalid acoustic measurement")
    return ticks[rows], np.rint(np.clip(selected * SCHEMA["scale"], -127, 127)).astype(np.int8)


def public_votes(z, files):
    names = set(files)
    with z.open("emozionalmente/metadata/evaluations.csv") as stream:
        rows = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))
        targets, _ = table.votes(files, [r for r in rows if r["file_name"] in names], 5)
    values = np.zeros((len(files), 8))
    values[:, CATEGORIES] = targets
    return values


def italian_data():
    with italian.archive() as z:
        files = italian.order(z)
        records = {name: table.table(z, "split/" + name) for name in ("train", "dev", "test")}
        for name, rows in records.items():
            if [len(rows), len({r["actor"] for r in rows})] != italian.SPEC["partition"][name]:
                raise ValueError("Changed Italian partition")
        selected, train, labels = assign(files, records)
        votes = public_votes(z, selected)
    keep = set(selected)
    banks = []
    order = []
    for path, block, _ in italian.source(files):
        with np.load(path, allow_pickle=False) as source:
            banks.append(select(block, source["ticks"], source["frames"], keep))
        order.extend(k for k in block if k in keep)
    if order != selected:
        raise ValueError("Feature order mismatch")
    return {
        "frames": np.concatenate([b[1] for b in banks]),
        "ticks": np.concatenate([b[0] for b in banks]),
        "train": np.array(train),
        "classes": np.full(len(selected), 7, dtype=np.int64),
        "votes": votes,
        "y": np.array(labels),
    }


def english_data():
    data.require_inputs()
    ratings.data.verified()
    train, actor, _, targets, _ = ratings.fit.arrays()
    with np.load(data.DEV, allow_pickle=False) as z:
        state = {k: z[k] for k in SCHEMA["export"] if k != "votes"}
    if not np.array_equal(train, state["train"]) or not np.array_equal(actor.argmax(1), state["y"]):
        raise ValueError("Changed mapping of English features")
    state["votes"] = targets
    return state


def examples():
    samples = []
    counts = {}
    for name, loader in [("english", english_data), ("italian", italian_data)]:
        block = loader()
        n = int(block["train"].sum())
        counts[name] = [n, len(block["train"]) - n]
        if counts[name] != [SCHEMA[name]["train"], SCHEMA[name]["dev"]]:
            raise ValueError("Unexpected development count")
        samples.append(block)
    fields = {k: np.concatenate([sample[k] for sample in samples]) for k in SCHEMA["export"]}
    fit.Examples(fields, "mixed", "cpu")
    return fields, counts


def initial():
    recorded = ratings.data.committed(ratings.LOCK)
    if ratings.sources() != recorded["inputs"]:
        raise ValueError("Changed listener source")
    first = ratings.float_reference(ratings.fit.parent(ratings.NAME)[1], ratings.assemble())
    target = SPEC["basis"]
    cfg = first["config"]
    if [cfg["width"], cfg["layers"], cfg["heads"], cfg["pool_width"]] != [
        target["initial_width"],
        target["layers"],
        target["heads"],
        target["initial_pool_width"],
    ]:
        raise ValueError("Unregistered architecture")
    return first


def key(trial):
    return ".".join(map(str, trial))


def prepare(folder, job):
    if ratings.data.committed(PLAN) != SPEC:
        raise ValueError("Uncommitted training protocol")
    fields, counts = examples()
    packed = folder / "examples.npz"
    np.savez(packed, **fields)
    files = {
        PLAN.name: PLAN,
        PROGRAM: Path("scripts") / PROGRAM,
        "v6_adaptation_gpu.py": Path("scripts/v6_adaptation_gpu.py"),
        "streaming_affect.py": Path("src/adaptive_s2s/streaming_affect.py"),
        packed.name: packed,
    }
    batch = fit.Examples(fields, "mixed", "cpu")
    parent = initial()
    model = fit.network(parent).eval()
    larger = grow(model, seed=SPEC["basis"]["partition_seed"])
    metadata = {}
    error = 0.0
    with torch.inference_mode():
        for domain in (6, 7, 8):
            ids = batch.dev[batch.codes[batch.dev] == domain][:12]
            inputs = batch.batch(ids)
            for a, b in zip(model(*inputs)[:2], larger(*inputs)[:2], strict=True):
                torch.testing.assert_close(a, b, atol=0.0002, rtol=0.0001)
                error = max(error, float((a - b).abs().max()))
    for label, network in (("matched", model), ("grown", larger)):
        target = folder / (label + ".pt")
        torch.save({"weights": network.state_dict(), "config": asdict(network.cfg)}, target)
        metadata[label] = {
            "config": asdict(network.cfg),
            "parameters": sum(p.numel() for p in network.parameters()),
        }
        files[target.name] = target
    dependencies = [
        Path(__file__),
        ratings.LOCK,
        ratings.data.LOCK,
        italian.PLAN,
        Path("src/adaptive_s2s/listener_growth.py"),
        Path("src/adaptive_s2s/wider_affect.py"),
    ]
    return files, {
        "job": job,
        "files": {k: digest(v) for k, v in files.items()},
        "counts": counts,
        "parents": metadata,
        "code": {str(p): digest(p) for p in dependencies},
        "initial_max_abs_logit_error": error,
    }


def launch(preview):
    job = uuid.uuid4().hex
    if not preview and DEV.exists():
        raise ValueError("Listener comparison already selected")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        files, request = prepare(folder, job)
        cmd = remote.assemble(
            folder,
            folder / "run" if preview else ROOT / job,
            "rating",
            PROGRAM,
            files,
            request,
            timeout=12600,
        )
        print(
            "prepared",
            job,
            cmd.count("--upload"),
            request["parents"],
            request["counts"],
            request["initial_max_abs_logit_error"],
            flush=True,
        )
        if not preview:
            remote.execute(cmd)


def verify_selection(record, checks, total):
    if len(checks) != total or len(record["grid"]) != total:
        raise ValueError("Missing epoch")
    for a, b in zip(record["grid"], checks, strict=True):
        if not math.isclose(a["loss"], b["loss"], abs_tol=1e-6):
            raise ValueError("Incorrect measured validation loss")
        for k in ("temperature", "listener_weight", "bias"):
            if not np.allclose(a["calibration"][k], b["calibration"][k], rtol=0.0005, atol=0.0005):
                raise ValueError("Calibration mismatch")
    selected = int(np.argmin([entry["loss"] for entry in record["grid"]]))
    if record["selected"] != selected:
        raise ValueError("Incorrect epoch lock")
    return selected


def trial_check(root, trial, record, inputs, batch):
    _, arm, seed = trial
    cfg = SPEC["train"]
    name = key(trial)
    dev = root / (name + ".npy")
    weights = root / (name + ".pt")
    if (
        record["predictions"] != digest(dev)
        or record["weights"] != digest(weights)
        or record["parameters"] != inputs["parents"][arm]["parameters"]
        or record["permutations"] != fit.orders(batch, cfg, seed)
        or record["steps"] != math.ceil(len(batch.train) / cfg["batch_size"]) * cfg["epochs"]
    ):
        raise ValueError("Mismatched fit or schedule")
    raw = np.load(dev, allow_pickle=False)
    n = cfg["epochs"] + 1
    if raw.shape != (n, len(batch.dev), 2, 8) or not np.isfinite(raw).all():
        raise ValueError("Invalid validation logits")
    checks = [
        fit.calibrate(a, batch.targets[batch.dev, 1], batch.codes[batch.dev], SPEC["tuning"])
        for a in raw
    ]
    best = verify_selection(record, checks, n)
    snap = torch.load(weights, map_location="cpu", weights_only=True)
    if (
        snap["config"] != (inputs["parents"][arm]["config"] | {"dropout": cfg["dropout"]})
        or snap["calibration"] != record["grid"][best]["calibration"]
    ):
        raise ValueError("Selected model differs from receipt")
    replay, _ = fit.evaluate(fit.network(snap), batch, SPEC)
    np.testing.assert_allclose(replay, raw[best], atol=0.002, rtol=0.0002)
    print(name, best, round(checks[best]["loss"], 6), flush=True)
    return record | {"replay_max_abs": float(np.abs(replay - raw[best]).max())}, raw[0]


def freeze(job):
    if len(job) != 32 or uuid.UUID(hex=job).hex != job:
        raise ValueError("Unknown job")
    root = ROOT / job
    request = root / "request.json"
    trial = json.loads(request.read_bytes())
    result = json.loads((root / "receipt.json").read_bytes())
    if result["request"] != digest(request) or result["job"] != job or trial["job"] != job:
        raise ValueError("Unknown training run")
    with tempfile.TemporaryDirectory() as temp:
        _, rebuilt = prepare(Path(temp), job)
    if any(v != trial[k] for k, v in rebuilt.items() if k != "initial_max_abs_logit_error"):
        raise ValueError("Trial inputs have changed")
    design = fit.trials(SPEC)
    if set(result["runs"]) != {key(row) for row in design}:
        raise ValueError("Missing arm")
    fields, _ = examples()
    runs = {}
    reference = {}
    for row in design:
        name = key(row)
        regime = row[0]
        batch = fit.Examples(fields, regime, "cpu")
        runs[name], start = trial_check(root, row, result["runs"][name], trial, batch)
        np.testing.assert_allclose(
            start, reference.setdefault(regime, start), atol=0.002, rtol=0.0002
        )
    write_once(
        DEV, result | {"runs": runs, "inputs": trial, "receipt": digest(root / "receipt.json")}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--preview", action="store_true")
    action.add_argument("--launch", action="store_true")
    action.add_argument("--freeze")
    args = parser.parse_args()
    if args.freeze:
        freeze(args.freeze)
    else:
        launch(args.preview)
