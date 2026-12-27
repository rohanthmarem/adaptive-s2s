from __future__ import annotations

import json
import os
import subprocess
from collections import Counter
from contextlib import ExitStack
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
from reasoning_floor_data import ARCHIVE, ROOT, digest, line, save, sha

from .reasoning_floor_time_controls import select_control, streamed
from .reasoning_floor_time_data import INDEX, LOCK, SPEC, source_files, split
from .reasoning_floor_time_evidence import ARMS, META, batch, scales, training_set
from .reasoning_floor_time_guard import HOME
from .reasoning_floor_time_heads import FORECAST, RIDGE, STEPS, TASKS, Heads, fit
from .reasoning_floor_time_policy import PRICE, SCHEDULE, Tree

SPEC_HASH = "653cc4605745b9f5ed2de85df13ab24a1bbb689b4037f0cf393777dc742b1ac0"
EVALUATION = ("scenario", "natural")
FILES = [
    "heads.npz",
    *(f"{part}_{view}.bin" for part in EVALUATION for view in ("meta", *ARMS)),
]


def committed(paths):
    outputs = {}
    for path in paths:
        key = path.relative_to(ROOT).as_posix()
        data = subprocess.check_output(
            ["git", "show", "HEAD:" + key],
            cwd=ROOT,
            timeout=5,
            stdin=subprocess.DEVNULL,
        )
        if sha256(data).hexdigest() != digest(path):
            raise ValueError("Uncommitted evaluation dependency " + key)
        outputs[key] = digest(path)
    return outputs


def settings():
    if digest(SPEC) != SPEC_HASH or os.getpriority(os.PRIO_PROCESS, 0) < 19:
        raise ValueError("Use the guarded registered protocol")
    spec = json.loads(SPEC.read_text())
    if not (
        spec["admission"]["bins_ms"] == list(SCHEDULE)
        and spec["endpoints"]["delay_price_per_160ms"] == PRICE
        and spec["estimation"]["steps"] == STEPS
        and spec["estimation"]["ridge"] == RIDGE
        and digest(INDEX) == spec["registration"]["inventory_sha256"]
    ):
        raise ValueError("Parameters differ from registration")
    return committed([*source_files(), SPEC, INDEX])


def check_lock():
    committed([LOCK])
    summary = json.loads(LOCK.read_text())
    if summary["source"] != settings() or set(summary["artifacts"]) != set(FILES):
        raise ValueError("Changed scoring inputs")
    for name in FILES:
        if digest(HOME / name) != summary["artifacts"][name]:
            raise ValueError("Missing or changed prediction " + name)
    return summary


def checkpoint(folder, name, compute):
    path = folder / (name + ".npz")
    marker = folder / (name + ".json")
    if marker.is_file():
        record = json.loads(marker.read_text())
        if digest(path) != record["sha256"]:
            raise ValueError("Changed checkpoint " + name)
        with np.load(path, allow_pickle=False) as data:
            return dict(data), record["metadata"]
    arrays, metadata = compute()
    np.savez(path, **arrays)
    partial = folder / (name + ".partial")
    partial.write_text(line({"metadata": metadata, "sha256": digest(path)}))
    partial.replace(marker)
    return arrays, metadata


def train(archive, sets, work, folder):
    index = json.loads(INDEX.read_text())

    def collect(part, size=None):
        def create():
            x, y, meta, info = training_set(archive, sets[part], size)
            if size:
                x[:, max(ARMS.values()) :] = 0
            return {"x": x, "y": y, "meta": meta}, info

        arrays, report = checkpoint(folder, part, create)
        return arrays["x"], arrays["y"], arrays["meta"], report

    x, y, meta, fitted = collect("fit", index["fitting_only"]["included"])
    if (
        fitted["counts"] != index["fitting_only"]
        or fitted["anchor_sha256"] != index["fit_anchor_sha256"]
    ):
        raise ValueError("Fitting rows differ from the registered inventory")
    c, truth, key, calibration = collect("calibrate")
    shared = x[:, : max(ARMS.values())]
    mu, scale = scales(shared)
    shared -= mu
    shared *= scale
    np.clip(shared, -5, 5, out=shared)
    models = {}
    report = {}

    def learn(width):
        model, history = fit(x, y, meta, mu, scale, width)
        temp = model.calibrate(c, key, truth)
        options = model.predict_prefix(c)
        return {
            k: getattr(model, k) for k in ("mean", "scale", "grid", "weight", "temp")
        }, {
            "width": width,
            "max_abs_gradient": history,
            "temperature_nll": temp,
            "fixed": {
                task: select_control(options, key, truth, task) for task in TASKS
            },
        }

    for arm, width in sorted(ARMS.items(), key=lambda item: -item[1]):
        states, report[arm] = checkpoint(folder, arm, lambda width=width: learn(width))
        models[arm] = Heads(**states)
        print(arm, "ready", flush=True)
    data = {
        arm + "_" + key: getattr(model, key)
        for arm, model in models.items()
        for key in ("mean", "scale", "grid", "weight", "temp")
    }
    np.savez(work / "heads.npz", **data)
    return models, {"fit": fitted, "calibrate": calibration, "arms": report}


def replay(x, model, meta, options, task, elapsed):
    tree = Tree(options["onset"], options[task], task)
    first = meta["onset"]
    for mode in ("exact", "bellman", "preserve_top"):
        streamed(tree, first, mode)
    compiled = tree.compile("exact")
    for i in range(0, len(x), 41):
        start = perf_counter_ns()
        plan = model.plan(x[i], task)
        elapsed.append((perf_counter_ns() - start) / 1000)
        if plan != compiled[i]:
            raise ValueError("Single-trigger and batch stopping rules differ")


def freeze(part, archive, rows, models, work):
    counts = Counter()
    raw = sha256()
    seen = set()
    tasks = tuple(TASKS) if part == "scenario" else ("continuation",)
    durations = {task: [] for task in tasks}
    with ExitStack() as stack:
        files = {
            name: stack.enter_context((work / f"{part}_{name}.bin").open("xb"))
            for name in ("meta", *models)
        }
        for row in rows:
            x, outcomes, meta = batch(archive, row, counts, raw)
            if outcomes is not None or row["part"] != part:
                raise ValueError("Unexpected label availability")
            seen.update(meta["id"])
            files["meta"].write(meta.tobytes())
            for name, model in models.items():
                options = model.predict_prefix(x)
                if name == "mixed":
                    for task in tasks:
                        replay(x, model, meta, options, task, durations[task])
                files[name].write(options.tobytes())
    if len(seen) != counts["included"]:
        raise ValueError("Repeated observations")
    for name in ("meta", *models):
        size = META.itemsize if name == "meta" else FORECAST.itemsize
        if (work / f"{part}_{name}.bin").stat().st_size != size * len(seen):
            raise ValueError("Lost observations")
    clock = {
        task: {
            "n": len(t),
            "p50": float(np.median(t)),
            "p95": float(np.percentile(t, 95)),
        }
        for task, t in durations.items()
    }
    return {
        "counts": dict(counts),
        "input_frames_sha256": raw.hexdigest(),
        "streamed_route_checks": 3 * len(seen) * len(tasks),
    }, clock


def publish(work, summary):
    if LOCK.exists():
        committed([LOCK])
        old = json.loads(LOCK.read_text())
        for key in ("source", "artifacts", "datasets", "calibration"):
            if summary[key] != old[key]:
                raise ValueError("Reproduction changed " + key)
        summary = old
    for name in FILES:
        if (HOME / name).exists() and digest(HOME / name) != summary["artifacts"][name]:
            raise ValueError("Would overwrite different local forecasts")
    for name in FILES:
        if not (HOME / name).exists():
            (work / name).replace(HOME / name)
    save(LOCK, summary)


def seal():
    source = settings()
    sets = split()
    folder = HOME / sha(line(source))
    folder.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=HOME) as tmp, ZipFile(ARCHIVE) as archive:
        work = Path(tmp)
        start = perf_counter_ns()
        models, training = train(archive, sets, work, folder)
        finished = perf_counter_ns()
        estimates = {}
        timings = {}
        for part in EVALUATION:
            estimates[part], timings[part] = freeze(
                part, archive, sets[part], models, work
            )
            print(part, estimates[part], flush=True)
        summary = {
            "sealed_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "source": source,
            "calibration": training,
            "datasets": estimates,
            "artifacts": {name: digest(work / name) for name in FILES},
            "evaluation_role_and_continuation_joined": False,
            "last_fit_attempt_with_checkpoint_loading_s": (finished - start) / 1e9,
            "single_prefix_to_exact_plan_us_excludes_feature_extraction_and_observation": timings,
        }
        publish(work, summary)
        print("forecast lock", digest(LOCK))
