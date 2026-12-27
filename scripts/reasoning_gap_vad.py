import hashlib
import json
import sysconfig
import time
import wave
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import onnxruntime as ort
from reasoning_gap_data import (
    CACHE,
    EXPERIMENT,
    PLAN_HASH,
    SPLITS,
    atomic,
    checked,
    digest,
    fingerprint,
    require,
    script_hashes,
    sessions,
    write_json,
)
from reasoning_gap_trigger import RULE, track

MODEL = Path(sysconfig.get_path("purelib")) / "faster_whisper/assets/silero_vad_v6.onnx"
PILOT = CACHE / "pilot.json"
BATCH = 256
SIZE = RULE["samples"]
PRIOR = RULE["previous_samples"]


def engine():
    checked(MODEL, RULE["sha256"])
    options = ort.SessionOptions()
    options.inter_op_num_threads = options.intra_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_cpu_mem_arena = False
    options.log_severity_level = 4
    model = ort.InferenceSession(
        str(MODEL), providers=["CPUExecutionProvider"], sess_options=options
    )
    require(
        [x.name for x in model.get_inputs()] == ["input", "h", "c"]
        and model.get_providers() == ["CPUExecutionProvider"],
        "Unexpected VAD graph",
    )
    return model


@contextmanager
def audio(row):
    with wave.open(str(row.audio), "rb") as handle:
        require(
            handle.getframerate() == 16000
            and handle.getsampwidth() == 2
            and handle.getnchannels() in (1, 2)
            and handle.getnframes() == row.samples,
            "Unexpected AMI audio format",
        )
        yield handle


def mono(raw, channels):
    values = np.frombuffer(raw, "<i2").astype(np.float32)
    if channels == 2:
        values = values.reshape(-1, 2).mean(1)
    return values / np.float32(32768)


class Silero:
    def __init__(self, model):
        self.model = model
        self.h = np.zeros((1, 1, 128), np.float32)
        self.c = np.zeros_like(self.h)
        self.context = np.zeros(PRIOR, np.float32)

    def push(self, signal):
        require(
            signal.ndim == 1 and len(signal) > 0 and len(signal) % SIZE == 0,
            "Partial VAD frame",
        )
        x = signal.reshape(-1, SIZE)
        inputs = np.empty((len(x), SIZE + PRIOR), np.float32)
        inputs[:, PRIOR:] = x
        inputs[0, :PRIOR] = self.context
        inputs[1:, :PRIOR] = x[:-1, -PRIOR:]
        self.context[:] = x[-1, -PRIOR:]
        p, self.h, self.c = self.model.run(
            None, {"input": inputs, "h": self.h, "c": self.c}
        )
        require(p.size == len(x), "Invalid VAD output count")
        return p.reshape(-1)


def infer(model, row, block):
    stream = Silero(model)
    outputs = np.empty(row.count, np.float32)
    pcm = hashlib.sha256()
    with audio(row) as wav:
        for i in range(0, row.count, block):
            frames = min(block, row.count - i)
            raw = wav.readframes(frames * SIZE)
            pcm.update(raw)
            outputs[i : i + frames] = stream.push(mono(raw, wav.getnchannels()))
    require(
        np.isfinite(outputs).all() and outputs.min() >= 0 and outputs.max() <= 1,
        "Invalid VAD",
    )
    return outputs, pcm.hexdigest()


def realtime(model, row):
    h = np.zeros((1, 1, 128), dtype=np.float32)
    c = np.zeros_like(h)
    context = np.zeros(PRIOR, np.float32)
    scores = np.empty(row.count, dtype=np.float32)
    with audio(row) as wav:
        for i in range(row.count):
            frame = mono(wav.readframes(SIZE), wav.getnchannels())
            sample = np.concatenate([context, frame])
            p, h, c = model.run(None, {"input": sample[None], "h": h, "c": c})
            scores[i] = p.item()
            context[:] = frame[-PRIOR:]
    return scores


def suffix_check(model, row):
    with audio(row) as wav:
        samples = mono(wav.readframes(SIZE * BATCH), wav.getnchannels())
    altered = samples.copy()
    cutoff = BATCH // 2 + 1
    suffix = altered[SIZE * cutoff :]
    suffix[:] = np.random.default_rng(7325).normal(0, 0.03, size=len(suffix))
    original, perturb = (Silero(model).push(s) for s in (samples, altered))
    np.testing.assert_array_equal(original[:cutoff], perturb[:cutoff])
    require(np.any(original[cutoff:] != perturb[cutoff:]), "Uninformative suffix check")
    return cutoff


def inputs():
    return {
        "plan": PLAN_HASH,
        "weights": RULE["sha256"],
        "block": BATCH,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "scripts": script_hashes("trigger", "data", "vad"),
    }


def pilot():
    start = time.monotonic()
    if PILOT.exists():
        report = json.loads(PILOT.read_bytes())
        require(report["inputs"] == inputs(), "Pilot mismatch")
        print(json.dumps(report), flush=True)
        return
    row = sessions("train")[0]
    model = engine()
    cutoff = suffix_check(model, row)
    stream_start = time.monotonic()
    reference = realtime(model, row)
    batch_start = time.monotonic()
    batched, pcm = infer(model, row, BATCH)
    elapsed = time.monotonic() - batch_start
    actual = track(batched.tolist())
    expected = track(reference.tolist())
    require(expected == actual, "Different VAD triggers for frame and batch paths")
    np.testing.assert_allclose(reference, batched, atol=1e-4, rtol=0)
    report = {
        "inputs": inputs(),
        "pcm_sha256": pcm,
        "seconds": row.count * 0.032,
        "frames": row.count,
        "candidates": len(actual[0]),
        "active": sum(actual[2]),
        "same_all_frames_triggers_and_limits": True,
        "prefix_invariance_frames": cutoff,
        "max_abs_probability_delta": float(np.max(np.abs(reference - batched))),
        "batch_s": elapsed,
        "serial_s": batch_start - stream_start,
        "total_s": time.monotonic() - start,
    }
    write_json(PILOT, report)
    print(json.dumps(report), flush=True)


def cache(splits, budget):
    require(json.loads(PILOT.read_bytes())["inputs"] == inputs(), "Pilot mismatch")
    items = sessions(*splits)
    model = engine()
    stamps = inputs()
    started = time.monotonic()
    records = []
    new_frames = 0
    for row in items:
        path = row.file("vad", ".npy")
        marker = path.with_suffix(".json")
        if not marker.is_file():
            if time.monotonic() - started >= budget:
                break
            t = time.monotonic()
            p, pcm = infer(model, row, BATCH)
            atomic(
                path,
                lambda handle, values=p: np.save(handle, values, allow_pickle=False),
            )
            record = {
                "source": fingerprint(stamps),
                "file": digest(path),
                "pcm": pcm,
                "frames": row.count,
                "elapsed": round(time.monotonic() - t, 6),
            }
            write_json(marker, record)
            new_frames += row.count
        else:
            record = json.loads(marker.read_bytes())
            require(record["source"] == fingerprint(stamps), "VAD cache drift")
            checked(path, record["file"])
        records.append(record)
        if len(records) % 10 == 0:
            print(
                len(records),
                len(items),
                round(time.monotonic() - started, 3),
                flush=True,
            )
    print("ready", len(records), "of", len(items), "new frames", new_frames, flush=True)
    if len(records) == len(items):
        name = "_".join(splits)
        summary = {
            "inputs": stamps,
            "split": list(splits),
            "count": len(records),
            "frames": sum(r["frames"] for r in records),
            "elapsed_s": round(sum(r["elapsed"] for r in records), 6),
            "records": fingerprint(records),
            "files": fingerprint([r["file"] for r in records]),
        }
        write_json(EXPERIMENT / f"gap_vad_{name}.json", summary)


def run(stage, budget):
    if stage == "pilot":
        pilot()
    elif stage == "vad":
        cache(SPLITS, budget)
    else:
        raise ValueError("Unknown VAD job")
