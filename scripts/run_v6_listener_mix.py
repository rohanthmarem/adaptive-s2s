import argparse
import json
import re
import tempfile
import uuid
from pathlib import Path

import numpy as np
import torch

from scripts import run_v6_exits as prior
from scripts import v6_exits_report as report
from scripts import v6_listener_mix_data as data
from scripts import v6_listener_mix_gpu as worker
from scripts import v6_listener_mix_schedule as mix
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

ROOT = prior.ROOT.with_name("listener_mix")
PROGRAM = Path(worker.__file__).name
CONFIG = data.CONFIG
SPEC = data.SPEC


def lock(parent):
    if parent not in CONFIG["parents"]:
        raise ValueError("Unknown model width")
    return data.PLAN.with_name(f"listener_mix_{parent}_dev.json")


def names(parent):
    return [f"{parent}.{mode}.{seed}" for mode, seed in worker.trials(CONFIG)]


def prepare(folder, job, parent):
    lock(parent)
    files, trial = prior.prepare(folder, job, parent)
    path = files["examples.npz"]
    with np.load(path, allow_pickle=False) as previous:
        payload, book = data.verified(dict(previous))
    examples, source, rotations = worker.split(payload, CONFIG, book, "cpu")
    for mode, seed in worker.trials(CONFIG):
        idx = CONFIG["base"]["seeds"].index(seed)
        bank, sample, _ = worker.prepare(examples, source, rotations[idx], mode, seed, CONFIG, book)
        worker.validate_schedule(CONFIG, sample, bank.train, seed)
    np.savez(path, **payload)
    for item in (data.LOCK, data.PLAN, Path(worker.__file__), Path(mix.__file__)):
        if item.name in files:
            raise ValueError("Training resource collision")
        files[item.name] = item
    trial["files"] = {k: digest(v) for k, v in files.items()}
    trial["code"].update(
        {
            str(p): digest(p)
            for p in (
                Path(__file__),
                Path(data.__file__),
                Path(worker.__file__),
                Path(mix.__file__),
            )
        }
    )
    trial["counts_by_source"] = book["rows"]
    return files, trial


def command(folder, target, files, manifest):
    cmd = prior.remote.assemble(
        folder, target, "mix", PROGRAM, files, manifest, timeout=SPEC["t4_guard_seconds"]
    )
    start = cmd.index("--download")
    end = cmd.index("--download-on-fail")
    if cmd[start + 1 : end] != [f"/content/results:{target}"]:
        raise ValueError("Unexpected download path")
    filenames = [
        "receipt.json",
        *(label + ext for label in names(manifest["parent"]) for ext in (".pt", ".npy")),
    ]
    downloads = [
        item
        for filename in filenames
        for item in ("--download", f"/content/results/{filename}:{target}/{filename}")
    ]
    return cmd[:start] + downloads + cmd[end:]


def launch(parent, preview):
    if not preview and lock(parent).exists():
        raise ValueError("Selection already frozen")
    job = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        files, manifest = prepare(folder, job, parent)
        target = folder / "preview" if preview else ROOT / job
        cmd = command(folder, target, files, manifest)
        print(
            job,
            cmd.count("--upload"),
            cmd.count("--download"),
            manifest["counts_by_source"],
            sum(path.stat().st_size for path in files.values()),
            flush=True,
        )
        if not preview:
            prior.remote.execute(cmd)


def expected_masks(source, ticks, seed, config):
    cfg = config["base"]
    sample = mix.schedule(config, source, seed)
    size = cfg["batch_size"]
    traces = []
    for epoch, order in enumerate(sample.draws, start=1):
        check = worker.MaskAudit(np.random.default_rng([epoch, seed, 911]))
        for start in range(0, len(order), size):
            lengths = ticks[order[start : start + size]]
            worker.base.augment(
                torch.zeros(len(lengths), 4, 1), torch.tensor(0.0), lengths, cfg["time_mask"], check
            )
        traces.append(check.trace.hexdigest())
    return traces


def verify_record(record, mode, seed, book, masks):
    expected = book["schedules"][str(seed)]
    donor = (
        book["donors"][str(seed)]
        if mode == "rotated"
        else mix.pin(np.arange(sum(book["rows"].values())))
    )
    if (
        mode not in CONFIG["modes"]
        or record["steps"] != CONFIG["maximum_steps"]
        or record["permutations"] != expected["permutations"]
        or record["donor_sha256"] != donor
        or record["masks"] != masks
        or len(masks) != CONFIG["base"]["epochs"]
        or record["seconds"] <= 0
        or not np.isfinite(record["seconds"])
    ):
        raise ValueError("Unexpected schedule, supervision or mask stream")


def verify_model(root, name, examples, trial, record):
    path = root / (name + ".pt")
    dev = root / (name + ".npy")
    if (
        record["weights"] != digest(path)
        or record["predictions"] != digest(dev)
        or record["parameters"] != trial["parameters"]["12"]
    ):
        raise ValueError("Changed checkpoint, prediction file or width")
    data = examples
    scores = np.load(dev, allow_pickle=False)
    reference = [worker.calibrations(block, data, prior.growth.SPEC) for block in scores]
    best = prior.check_epochs(record, reference, CONFIG["base"]["epochs"] + 1)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["config"] != (trial["config"] | {"dropout": CONFIG["base"]["dropout"]}):
        raise ValueError("Changed encoder shape")
    reader = worker.ExitReader(worker.listener.network(state).eval())
    replay = worker.development(reader, data, CONFIG["base"]["batch_size"])
    np.testing.assert_allclose(replay, scores[best], atol=0.002, rtol=0.0002)
    sizes, errors = prior.check_slice(state, data.batch(data.dev[:6]))
    if sizes != trial["parameters"]:
        raise ValueError("Changed prefix size")
    print(name, best, round(reference[best][-1]["loss"], 6), flush=True)
    return record | {
        "replay_max_abs": float(np.abs(replay - scores[best]).max()),
        "slice_max_abs": errors,
    }, scores[0]


def freeze(parent, job):
    if not re.fullmatch("[a-f0-9]{32}", job):
        raise ValueError("Bad job ID")
    root = ROOT / job
    request = root / "request.json"
    trial = json.loads(request.read_bytes())
    receipt = root / "receipt.json"
    result = json.loads(receipt.read_bytes())
    if (
        result["request"] != digest(request)
        or result["job"] != job
        or set(result["runs"]) != set(names(parent))
    ):
        raise ValueError("Worker output did not match assigned runs")
    with tempfile.TemporaryDirectory() as temp:
        files, rebuilt = prepare(Path(temp), job, parent)
        if rebuilt != trial:
            raise ValueError("Updated request")
        with np.load(files["examples.npz"], allow_pickle=False) as bank:
            source = bank["source"]
            ticks = bank["ticks"]
    seen = {}
    book = committed(data.LOCK)
    origin, before = report.sources(parent)
    examples = worker.listener.Examples(prior.growth.examples()[0], "mixed", "cpu")
    traces = {seed: expected_masks(source, ticks, seed, CONFIG) for seed in CONFIG["base"]["seeds"]}
    for mode, seed in worker.trials(CONFIG):
        name = f"{parent}.{mode}.{seed}"
        record = result["runs"][name]
        verify_record(record, mode, seed, book, traces[seed])
        seen[name], start = verify_model(root, name, examples, trial, record)
        comparable = f"{parent}.shared.{seed}"
        path = origin / (comparable + ".npy")
        if digest(path) != before[comparable]["predictions"]:
            raise ValueError("Changed reference training run")
        initial = np.load(path, allow_pickle=False)[0]
        np.testing.assert_allclose(start, initial, **CONFIG["initial_dev_tolerance"])
        seen[name]["initial_max_abs"] = float(np.abs(start - initial).max())
    write_once(lock(parent), result | {"inputs": trial, "receipt": digest(receipt), "runs": seen})


def sources(parent):
    data.validate_plan()
    record = committed(lock(parent))
    job = record["job"]
    root = ROOT / job
    req = root / "request.json"
    if (
        not re.fullmatch("[a-f0-9]{32}", job)
        or digest(req) != record["request"]
        or digest(root / "receipt.json") != record["receipt"]
        or json.loads(req.read_bytes()) != record["inputs"]
        or record["inputs"]["parent"] != parent
        or set(record["runs"]) != set(names(parent))
        or record["inputs"]["files"][data.LOCK.name] != digest(data.LOCK)
    ):
        raise ValueError("Invalid development seal")
    for path, sha in record["inputs"]["code"].items():
        if digest(Path(path)) != sha:
            raise ValueError("Modified development script")
    return root, record["runs"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("parent", choices=CONFIG["parents"])
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--preview", action="store_true")
    action.add_argument("--launch", action="store_true")
    action.add_argument("--freeze")
    args = cli.parse_args()
    if args.freeze:
        freeze(args.parent, args.freeze)
    else:
        launch(args.parent, args.preview)
