from __future__ import annotations

import json
import os
import subprocess
from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
from reasoning_floor_context import NATIVE, SLICES, STATE, WIDTH, Timeline
from reasoning_floor_data import (
    ARCHIVE,
    CACHE,
    EXPERIMENT,
    FEEDBACK,
    INDEX,
    INVENTORY,
    PARTS,
    ROOT,
    STARTERS,
    VOCAB,
    candidates,
    digest,
    frame_offset,
    frame_path,
    line,
    ordered,
    save,
    window,
    words,
)
from reasoning_floor_labels import Label, labels
from reasoning_floor_model import (
    ARMS,
    ARMS_INDEX,
    DT,
    GUIDED,
    ITERATIONS,
    LAMBDA,
    RAW,
    acoustic,
    cross_entropy,
    fit,
    project,
)

SPEC = EXPERIMENT / "reasoning_floor_protocol.json"
SPEC_SHA = "3ced166f001e9092b9f66d1ab695a374ce3e54de1cc7f7b3bf6f46388616541b"
LOCK = EXPERIMENT / "reasoning_floor_lock.json"
MANIFEST = CACHE / "guided.json"
GUIDE = CACHE / "guided.npy"
SCORES = CACHE / "locked.npz"
BUNDLE = CACHE / "policy.npz"
KEYS = np.dtype(
    [
        ("id", "S32"),
        ("team", "U8"),
        ("speaker", "U16"),
        ("word", "U10"),
        ("ticks", "u1"),
        ("overlap", "?"),
        ("official", "?"),
    ]
)


def configuration():
    if digest(SPEC) != SPEC_SHA:
        raise ValueError("The registered protocol changed")
    settings = json.loads(SPEC.read_text())
    data = settings["inputs"]
    if not (
        digest(INDEX) == data["windows_sha256"]
        and digest(INVENTORY) == data["inventory_sha256"]
        and digest(MANIFEST) == data["guided_manifest_sha256"]
        and digest(EXPERIMENT / "reasoning_floor_fit_counts.json")
        == data["training_only_counts_sha256"]
    ):
        raise ValueError("Inputs differ from registration")
    inventory = json.loads(INVENTORY.read_text())
    manifest = json.loads(MANIFEST.read_text())
    if not (
        manifest["width"] == STATE
        and manifest["windows_sha256"] == digest(INDEX)
        and manifest["features_sha256"] == digest(GUIDE)
        and manifest["ticks"] == inventory["ticks"]
        and manifest["rows"] == inventory["windows"]
    ):
        raise ValueError("Wrong frozen features")
    model = settings["model"]
    if not (
        model["steps"] == ITERATIONS
        and model["ridge"] == LAMBDA
        and list(ARMS) == settings["features"]["arms"]
        and FEEDBACK == set(settings["admission"]["feedback"])
        and STARTERS == set(settings["admission"]["other_starters"])
    ):
        raise ValueError("Frozen design changed")
    return inventory, manifest


def source_hashes():
    directory = Path(__file__).resolve().parent
    return {
        p.name: digest(p)
        for p in [
            Path(__file__).resolve(),
            *sorted(directory.glob("reasoning_floor*.py")),
        ]
    }


def committed(path):
    relative = path.relative_to(ROOT).as_posix()
    data = subprocess.check_output(
        ["git", "show", "HEAD:" + relative],
        cwd=ROOT,
        timeout=5,
        stdin=subprocess.DEVNULL,
    )
    if sha256(data).hexdigest() != digest(path):
        raise ValueError(f"Uncommitted input {relative}")


def open_guided(source, inventory):
    if np.lib.format.read_magic(source) != (1, 0):
        raise ValueError("Expected NumPy v1 feature archive")
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(source)
    if shape != (inventory["ticks"], STATE) or fortran or dtype != np.dtype("<f2"):
        raise ValueError("Expected contiguous frozen ticks")
    position = source.tell()
    if GUIDE.stat().st_size != position + inventory["ticks"] * STATE * 2:
        raise ValueError("Misaligned hidden array")
    center, basis, fraction = project(source, inventory["counts"]["fit"]["ticks"])
    source.seek(position)
    return center, basis, fraction


def raw_block(data, offset, start, end, checksum):
    data.seek(offset + start * NATIVE * 2)
    block = data.read((end - start) * NATIVE * 2)
    checksum.update(block)
    return np.frombuffer(block, dtype="<f2").reshape(end - start, NATIVE).astype(DT)


def keys(row, word, observation):
    start, end = word.span
    values = (
        word.opaque,
        row["team"],
        word.speaker,
        word.text,
        (end - start) // 4,
        observation.overlap,
        row["split"] == "validation",
    )
    if len(word.speaker) > 16 or len(word.text) > 10 or len(row["team"]) > 8:
        raise ValueError("Truncated comparison key")
    return values


def block(part, history, zip_file, windows, guide, center, basis, raw_hash, model=None):
    n = history["counts"][part]["eligible"]
    data = np.empty((n, WIDTH), DT)
    held = part == "evaluation"
    if held != (model is not None):
        raise ValueError("Held inputs require a fixed model")
    y = None if held else np.empty(n, np.int8)
    meta = np.empty(n, KEYS) if held else None
    fast = []
    first = guide.tell()
    cursor = 0
    for row in ordered():
        if row["part"] != part:
            continue
        items = words(zip_file, row, Counter())
        timeline = Timeline(items)
        mapping = (
            None if held else labels(zip_file, row, released=part == "calibration")
        )
        with frame_path(row["meeting"]).open("rb") as data_file:
            offset = frame_offset(data_file, row["ticks"])
            for i, w in candidates(items, row["samples"], Counter()):
                if next(windows) != line(window(row, w)):
                    raise ValueError("Feature and word identities disagree")
                start, end = w.span
                nt = (end - start) // 4
                raw = raw_block(data_file, offset, start, end, raw_hash)
                hidden = (
                    np.frombuffer(guide.read(nt * STATE * 2), dtype="<f2")
                    .reshape(nt, STATE)
                    .astype(DT)
                )
                view = data[cursor]
                then = perf_counter_ns()
                obs = timeline.at(w)
                obs.fill(view)
                acoustic(view, raw, hidden, center, basis)
                view[SLICES["lag"]] = 0
                if held:
                    action = model.provisional(view)
                    fast.append((action, perf_counter_ns() - then))
                    meta[cursor] = keys(row, w, obs)
                else:
                    y[cursor] = mapping.get(w.key, Label(0, "", False)).role
                view[SLICES["lag"]] = timeline.delayed_activity(i)
                cursor += 1
    if (
        cursor != n
        or (guide.tell() - first) != history["counts"][part]["ticks"] * STATE * 2
    ):
        raise ValueError("Mismatched rows or tick counts")
    print(part, n, "examples", flush=True)
    return data, y, meta, fast


def donors(meta):
    members = defaultdict(list)
    for i, r in enumerate(meta):
        bucket = tuple(r[field] for field in ("speaker", "word", "ticks", "overlap"))
        members[bucket].append(i)
    source = np.arange(len(meta))
    for group in members.values():
        seq = sorted(group, key=lambda i: meta["id"][i])
        source[seq] = seq[1:] + seq[:1]
    if len(set(source)) != len(meta):
        raise ValueError("Invalid acoustic swap")
    return source


def invalidations(model, x, meta, p, fast):
    current = ARMS_INDEX["fused"]
    selected = p[:, current].argmax(1)
    selected[p[:, current].max(1) < 0.75] = 3
    if not np.array_equal(selected, [i for i, _ in fast]):
        raise ValueError("Single-row and batch actions differ")
    original = x[:, SLICES["lag"]].copy()
    x[:, SLICES["lag"]] = original[::-1]
    modified = model.predict(x)
    x[:, SLICES["lag"]] = original
    for i, arm in enumerate(ARMS):
        if not arm.endswith("160") and not np.array_equal(p[:, i], modified[:, i]):
            raise ValueError("Immediate action accessed the future")
    source = donors(meta)
    for section in (RAW, GUIDED):
        x[:, section] = x[source, section]
    result = model.predict(x)
    for arm in ("word", "duration", "context", "context160"):
        index = ARMS_INDEX[arm]
        if not np.array_equal(p[:, index], result[:, index]):
            raise ValueError("A lexical arm changed after acoustic swaps")
    return result[:, current], source


def publish(result, bundle, scores):
    expected = result
    if LOCK.exists():
        committed(LOCK)
        expected = json.loads(LOCK.read_text())
        for key in (
            "source",
            "guided",
            "protocol_sha256",
            "selected_raw_frame_bytes_sha256",
            "bundle_sha256",
            "predictions_sha256",
        ):
            if expected[key] != result[key]:
                raise ValueError(f"Reproduction differs in {key}")
    for path, destination in ((bundle, BUNDLE), (scores, SCORES)):
        if destination.exists() and digest(path) != digest(destination):
            raise ValueError("Refusing to replace a different artifact")
    for path, destination in ((bundle, BUNDLE), (scores, SCORES)):
        if destination.exists():
            path.unlink()
        else:
            path.replace(destination)
    save(LOCK, expected)


def seal(inventory, manifest):
    committed(SPEC)
    if os.getpriority(os.PRIO_PROCESS, 0) < 19:
        raise ValueError("Expected the guarded serial CPU runner")
    raw_hash = sha256()
    bundle = CACHE / "policy.candidate.npz"
    scores = CACHE / "predictions.candidate.npz"
    start = perf_counter_ns()
    with (
        ZipFile(ARCHIVE) as archive,
        INDEX.open() as windows,
        GUIDE.open("rb") as guided,
    ):
        center, basis, pca = open_guided(guided, inventory)

        def data(part, model=None):
            return block(
                part,
                inventory,
                archive,
                windows,
                guided,
                center,
                basis,
                raw_hash,
                model,
            )

        x, y, _, _ = data(PARTS[0])
        major = np.bincount(y, minlength=4)
        lexicon = np.argmax(x[:, SLICES["word"]], axis=1)
        tally = np.zeros((len(VOCAB), 4), np.int32)
        np.add.at(tally, (lexicon, y), 1)
        before = perf_counter_ns()
        model, trace = fit(x, y)
        trained = perf_counter_ns()
        del x, y
        calibration, target, _, _ = data(PARTS[1])
        model.normalize(calibration)
        model.calibrate(calibration, target)
        posterior = model.predict(calibration)
        losses = {
            arm: float(cross_entropy(posterior[:, i], target))
            for i, arm in enumerate(ARMS)
        }
        del posterior, calibration, target
        np.savez(
            bundle,
            center=center,
            basis=basis,
            mean=model.mean,
            scale=model.scale,
            weights=model.weights,
            temperatures=model.temperatures,
            tally=tally,
            base_rates=major,
        )
        inputs, other, meta, fast = data(PARTS[2], model)
        if other is not None or next(windows, None) is not None or guided.read(1):
            raise ValueError("Labels or rows leaked into the evaluation features")
    model.normalize(inputs)
    p = model.predict(inputs)
    shuffled, source = invalidations(model, inputs, meta, p, fast)
    elapsed = np.asarray([cost for _, cost in fast], np.float64) * 0.001
    np.savez(scores, meta=meta, probabilities=p, shuffled=shuffled, source=source)
    result = {
        "sealed_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "protocol_sha256": SPEC_SHA,
        "source": source_hashes(),
        "guided": manifest,
        "numpy": np.__version__,
        "fit_only_variance_fraction": pca,
        "fit_n": int(major.sum()),
        "gradient_max_abs_by_arm": trace,
        "arms": list(ARMS),
        "calibration_nll": losses,
        "temperatures": model.temperatures.tolist(),
        "selected_raw_frame_bytes_sha256": raw_hash.hexdigest(),
        "bundle_sha256": digest(bundle),
        "predictions_sha256": digest(scores),
        "class_counts_and_acts_opened_for_evaluation": False,
        "evaluation_n": len(meta),
        "swap_rows": int(np.sum(source != np.arange(len(meta)))),
        "serial_replay_us_excludes_encoder_and_io": {
            "n": len(fast),
            "median": float(np.median(elapsed)),
            "p95": float(np.percentile(elapsed, 95)),
            "max": float(elapsed.max()),
        },
        "fit_solver_seconds": (trained - before) / 1e9,
        "wall_before_seal_s": (perf_counter_ns() - start) / 1e9,
        "elements": {
            "single_row_role_checks": len(fast),
            "delayed_column_permutation_checks": len(fast),
            "lexical_permutation_checks": len(fast),
        },
        "replay_order": ["index", "inventory", "fit", "score"],
    }
    publish(result, bundle, scores)
    print(json.dumps(result))


def verify_lock(manifest):
    committed(LOCK)
    value = json.loads(LOCK.read_text())
    if not (
        value["protocol_sha256"] == SPEC_SHA
        and value["guided"] == manifest
        and value["source"] == source_hashes()
        and value["bundle_sha256"] == digest(BUNDLE)
        and value["predictions_sha256"] == digest(SCORES)
        and value["evaluation_n"] == 5304
    ):
        raise ValueError("Frozen data or model changed")
    return value


def run(stage):
    inventory, manifest = configuration()
    if stage == "fit":
        seal(inventory, manifest)
    elif stage == "score":
        from reasoning_floor_score import score

        score(verify_lock(manifest))
    else:
        raise ValueError("Use fit or score")
