import json
import time
import wave
from zipfile import ZipFile

import numpy as np
from reasoning_gap_data import (
    CONTINUOUS,
    EXPERIMENT,
    PLAN,
    PLAN_HASH,
    ROOT,
    SPLITS,
    atomic,
    checked,
    digest,
    fingerprint,
    require,
    script_hashes,
    sessions,
    validate_manifest,
    write_json,
)
from reasoning_gap_trigger import track

VAD = EXPERIMENT / "gap_vad_train_validation_test.json"
FEATURES = EXPERIMENT / "gap_features.json"
BASE = "experiments/encoder_v6/continuous_events_plan.json"
INPUT = json.loads((ROOT / BASE).read_bytes())
DEPLOYED = json.loads(
    (ROOT / "experiments/encoder_v6/continuous_delivery_plan.json").read_bytes()
)
WIDTH = {"v5": 128, "small": 320, "large": 384, "gamma_int8": 320}


def vad_features(probabilities, active, events):
    p = np.asarray(probabilities, dtype=np.float64)
    mask = np.asarray(active, dtype=np.float64)
    require(p.shape == mask.shape and p.ndim == 1, "Unaligned VAD")
    stop = np.array([e.stop for e in events], dtype=np.int64)
    span = stop - np.array([e.start for e in events], dtype=np.int64)
    count = np.array([e.count for e in events], dtype=np.int64)
    quiet = np.array([e.preceding for e in events], dtype=np.int64)
    columns = [
        np.log1p(count),
        np.log1p(span),
        count / span,
        np.log1p(np.minimum(quiet, 256)),
        p[stop - 1],
    ]
    for signal in (mask, p):
        cumulative = np.r_[0.0, np.cumsum(signal)]
        for length in (5, 15, 32, 64, 128, 256):
            start = np.maximum(0, stop - length)
            columns.append((cumulative[stop] - cumulative[start]) / (stop - start))
    return np.column_stack(columns).astype(np.float32)


def mean_prefix(data, end, width):
    output = np.zeros((len(end), data.shape[1]), np.float32)
    for i, stop in enumerate(end):
        if stop > 0:
            output[i] = data[max(0, stop - width) : stop].mean(0, dtype=np.float32)
    return output


def raw_features(data, ticks):
    require(
        data.shape[1] == 42 and len(data) >= ticks.max(initial=0) * 4,
        "Invalid frame channel shape",
    )
    return np.column_stack(
        (mean_prefix(data, ticks * 4, 8), mean_prefix(data, ticks * 4 - 8, 16))
    )


def energy_errors(audio, previous, current):
    frames = np.lib.stride_tricks.sliding_window_view(audio, 640, axis=1)[:, ::320]
    db = 10 * np.log10(np.maximum((frames * frames).mean(2), 1e-12))
    estimated = db[:, :-1] - 12 * previous[:, None] + 12
    next_db = db[:, 1:]
    peak = np.where(
        next_db > estimated,
        0.75 * estimated + 0.25 * next_db,
        0.996 * estimated + 0.004 * np.maximum(next_db, -45),
    )
    prediction = np.clip((next_db - peak + 12) / 12, -4, 4)
    return np.abs(current[:, None] - prediction)


def clock_check(row, frames):
    samples = []
    at = np.linspace(2, min(len(frames), row.samples // 320) - 3, 128, dtype=int)
    at = at[np.abs(frames[at - 1, 32]) < 4]
    require(len(at) >= 32, "Insufficient unclipped clock witnesses")
    with wave.open(str(row.audio), "rb") as handle:
        for i in at:
            handle.setpos(int((i - 2) * 320))
            data = np.frombuffer(handle.readframes(1280), dtype="<i2")
            samples.append(data.reshape(-1, handle.getnchannels()))
    audio = np.asarray(samples, dtype=np.float32).mean(2) / np.float32(32768)
    errors = energy_errors(
        audio, frames[at - 1, 32].astype(float), frames[at, 32].astype(float)
    )
    require(errors[:, 0].max() < 0.004, "Acoustic features shifted against PCM")
    return [len(at), float(errors[:, 0].max()), int((errors[:, 1] > 0.004).sum())]


def states(data, ticks, name):
    require(
        (ticks > 0).all() and ticks.max(initial=0) <= len(data), "Invalid state range"
    )
    result = {name: np.asarray(data[ticks - 1], dtype=np.float32)}
    if name == "small":
        result["past"] = mean_prefix(data, ticks - 10, 15)
        shifted = np.zeros_like(result[name])
        keep = ticks > 63
        shifted[keep] = data[ticks[keep] - 64]
        result["shift"] = shifted
    return result


def source_metadata(row, frames, name):
    expected = {"frames": frames, "ticks": row.ticks}
    if name == "gamma_int8":
        return expected | {
            "graph": DEPLOYED["inputs"]["out/encoder_v6/gamma232/ticks.onnx"],
            "weights": DEPLOYED["inputs"]["out/encoder_v6/gamma232/readout.pt"],
            "stream": PLAN["sources"]["src/adaptive_s2s/overlap_encoder.py"],
            "backend": PLAN["sources"]["src/adaptive_s2s/affect_onnx.py"],
            "builder": PLAN["sources"]["scripts/v6_continuous_graph.py"],
        }
    return expected | {
        "encoder": INPUT["inputs"][name]["sha"],
        "plan": PLAN["sources"][BASE],
        "inputs": [
            PLAN["sources"][key]
            for key in (
                "src/adaptive_s2s/continuous_events.py",
                "src/adaptive_s2s/streaming_affect.py",
                "src/adaptive_s2s/causal_prosody.py",
                "scripts/v6_continuous_data.py",
            )
        ],
    }


def packed_states(path, count, ticks):
    width = WIDTH["gamma_int8"]
    result = np.empty((len(ticks), width), np.float32)
    require(
        (ticks > 0).all() and (ticks <= count).all() and (np.diff(ticks) >= 0).all(),
        "Invalid int8 clock",
    )
    with ZipFile(path) as pack, pack.open("hidden.npy") as data:
        require(
            np.lib.format.read_magic(data) == (1, 0), "Unsupported int8 cache version"
        )
        shape, order, kind = np.lib.format.read_array_header_1_0(data)
        require(
            shape == (count, width) and not order and kind == np.float32,
            "Invalid int8 states",
        )
        for first in range(0, count, 512):
            end = min(count, first + 512)
            block = np.frombuffer(data.read((end - first) * width * 4), kind).reshape(
                -1, width
            )
            selected = (ticks > first) & (ticks <= end)
            result[selected] = block[ticks[selected] - 1 - first]
        require(not data.read(1), "Trailing hidden values")
    return result


def extract_states(row, frames, ticks, name):
    graph = name == "gamma_int8"
    stem = CONTINUOUS / name / row.meeting
    info = json.loads(stem.with_suffix(".json").read_bytes())
    require(
        info["inputs"] == source_metadata(row, frames, name), f"Unexpected {name} cache"
    )
    path = stem.with_suffix(".npz" if graph else ".npy")
    checked(path, info["sha"])
    if graph:
        return {name: packed_states(path, row.ticks, ticks)}, info["sha"]
    hidden = np.load(path, mmap_mode="r", allow_pickle=False)
    require(hidden.shape == (row.ticks, WIDTH[name]), "Wrong state shape")
    return states(hidden, ticks, name), info["sha"]


def read_vad(rows):
    stamp = json.loads(VAD.read_bytes())
    verify = stamp["inputs"]
    require(
        verify["plan"] == PLAN_HASH
        and tuple(stamp["split"]) == SPLITS
        and stamp["count"] == len(rows),
        "Unexpected VAD record set",
    )
    validate_manifest(verify["scripts"])
    records = [json.loads(row.file("vad", ".json").read_bytes()) for row in rows]
    require(stamp["records"] == fingerprint(records), "VAD records changed")
    return {
        row.meeting: record["file"] for row, record in zip(rows, records, strict=True)
    }


def build(row, vad_hash):
    path = row.file("vad", ".npy")
    checked(path, vad_hash)
    p = np.load(path, allow_pickle=False)
    require(p.shape == (row.count,), "Invalid VAD track length")
    events, limits, active = track(p.tolist())
    ticks = np.array([e.tick for e in events], np.int64)
    features = {
        "stops": np.array([e.stop for e in events], np.int64),
        "limits": np.array(limits, np.int64),
        "ticks": ticks,
        "vad": vad_features(p, active, events),
    }
    frames = np.load(row.frames, mmap_mode="r", allow_pickle=False)
    require(
        frames.shape == (row.ticks * 4, 42) and frames.dtype == np.float16,
        "Wrong raw feature shape",
    )
    witness = clock_check(row, frames)
    features["raw"] = raw_features(frames, ticks)
    del frames
    raw_hash = digest(row.frames)
    hashes = {"raw": raw_hash, "vad": vad_hash}
    for name in WIDTH:
        if name == "gamma_int8" and row.split == "train":
            continue
        block, hashes[name] = extract_states(row, raw_hash, ticks, name)
        features.update(block)
    require(all(np.isfinite(x).all() for x in features.values()), "Non-finite feature")
    dest = row.file("inputs")
    atomic(dest, lambda file: np.savez(file, **features))
    return {
        "file": digest(dest),
        "inputs": hashes,
        "triggers": len(events),
        "frames": row.count,
        "active": sum(active),
        "clock": witness,
        "wall": fingerprint([list(map(int, features["stops"])), limits]),
    }


def provenance():
    return {
        "plan": PLAN_HASH,
        "scripts": script_hashes("features", "trigger", "data"),
        "vad": digest(VAD),
    }


def prepare(budget):
    rows = sessions(*SPLITS)
    scores = read_vad(rows)
    inputs = provenance()
    started = time.monotonic()
    records = {}
    for row in rows:
        marker = row.file("inputs", ".json")
        if not marker.exists():
            if time.monotonic() - started > budget:
                print("Saved", len(records), "of", len(rows), flush=True)
                return
            record = build(row, scores[row.meeting]) | {"source": fingerprint(inputs)}
            write_json(marker, record)
        record = json.loads(marker.read_bytes())
        require(record["source"] == fingerprint(inputs), "Feature builder changed")
        checked(row.file("inputs"), record["file"])
        records[row.meeting] = record
        if len(records) % 20 == 0:
            print(len(records), "of", len(rows), flush=True)
    report = {
        "inputs": inputs,
        "records": fingerprint(records),
        "pcm_alignment": {
            "relative_energy_abs_tolerance": 0.004,
            "checked": sum(record["clock"][0] for record in records.values()),
            "max_abs_error": max(record["clock"][1] for record in records.values()),
            "fails_with_20ms_shift": sum(
                record["clock"][2] for record in records.values()
            ),
        },
        "counts": {
            s: {
                key: sum(records[row.meeting][key] for row in rows if row.split == s)
                for key in ("frames", "triggers", "active")
            }
            for s in SPLITS
        },
    }
    write_json(FEATURES, report)
    print(report["counts"], flush=True)


def records_for(*splits):
    rows = sessions(*SPLITS)
    lock = json.loads(FEATURES.read_bytes())
    records = {
        r.meeting: json.loads(r.file("inputs", ".json").read_bytes()) for r in rows
    }
    require(
        lock["inputs"] == provenance() and lock["records"] == fingerprint(records),
        "Feature lock mismatch",
    )
    return [(r, records[r.meeting]["file"]) for r in rows if r.split in splits]


def read(row, expected, *columns):
    path = row.file("inputs")
    checked(path, expected)
    with np.load(path, allow_pickle=False) as values:
        return {k: values[k] for k in columns or values.files}
