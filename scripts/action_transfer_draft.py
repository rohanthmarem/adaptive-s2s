import argparse
import gc
import hashlib
import json
import resource
import time
import wave
from collections import Counter, deque
from pathlib import Path

import numpy as np
from action_transfer_icsi import CONFIG, digest
from action_transfer_stage import (
    CACHE,
    PLAN,
    atomic,
    audio_path,
    fold,
    identifier,
    read_manifest,
    read_plan,
)
from action_transfer_stream import FRAME_MS, QUIET, SILENCE_MS, Gate, fixed_rms

SPEC = read_plan()
REPO = PLAN.parents[2]
FRONT = REPO / "src/adaptive_s2s"
FEATURES = CACHE / "features"
MODELS = {
    "v5": REPO / "out/causal_prosody_v5_rank/student.pt",
    "unit232": REPO / "out/encoder_v6/unit232/pretrained.pt",
    "scale232": REPO / "out/encoder_v6/scale232/pretrained.pt",
}
RATE = 48000
NATIVE = RATE * FRAME_MS // 1000
WINDOW_MS = SPEC["signal"]["acoustic_history_ms"]
WINDOW = RATE * WINDOW_MS // 1000
TICKS = WINDOW_MS // 80
TAPS = np.sinc((np.arange(63) - 31) * 0.3) * np.hamming(63)
FIR = (TAPS / TAPS.sum()).astype(np.float32)
CONTROL = SPEC["signal"]["seed"]


def decline_hidden(row):
    if fold(row["clip"]) not in ("train", "dev"):
        raise ValueError("Sealed evaluation clip")


def model_digest(name):
    value = digest(MODELS[name])
    if value != SPEC["models"][name]:
        raise ValueError("Wrong encoder weights")
    return value


def stamp(row, name, front=""):
    files = [
        Path(__file__),
        CONFIG,
        PLAN,
        FRONT / "causal_prosody.py",
        FRONT / "delivery_model.py",
        Path(__file__).with_name("action_transfer_stream.py"),
    ]
    if name != "raw":
        files.extend([FRONT / "affect_runtime.py", FRONT / "streaming_affect.py"])
    return identifier(
        {
            "audio": row["audio"],
            "arm": name,
            "weights": SPEC["models"].get(name),
            "front": front,
            "code": {f.name: digest(f) for f in files},
        }
    )


def cache_path(row, name):
    return FEATURES / name / (row["audio"] + ".npz")


def save(path, signature, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp, signature=signature, **arrays)
    tmp.replace(path)


def cached(path, key):
    if not path.exists():
        return False
    with np.load(path, allow_pickle=False) as data:
        return data["signature"].item() == key


def timing(gate, burst):
    binary = list(gate.binary)
    confidence = list(gate.history)
    result = [np.log1p(burst)]
    for stop in (8, 16, 31, 63, 156):
        tail = confidence[-stop:]
        result.extend([sum(binary[-stop:]) / stop, sum(tail) / (200 * stop), max(tail) / 200])
    return result


def audio_window(history):
    prefix = b"".join(list(history)[:-QUIET])
    n = 2 * (WINDOW + len(FIR) - 1)
    samples = np.frombuffer(prefix[-n:].rjust(n, b"\0"), dtype="<i2").astype(np.float32) / 32768
    return np.convolve(samples, FIR, mode="valid")[2::3].copy()


class Listener:
    def __init__(self):
        self.history = deque(maxlen=WINDOW // NATIVE + QUIET + 1)
        self.gate = Gate()
        self.trace = bytearray()

    def consume(self, frame):
        if len(frame) != 2 * NATIVE:
            raise ValueError("Incomplete native frame")
        self.history.append(frame)
        level = int(200 * fixed_rms(frame))
        self.trace.append(level)
        burst = self.gate.feed(level)
        if burst:
            return self.gate.frame * FRAME_MS, timing(self.gate, burst), audio_window(self.history)
        return None


def feed_wave(wav, extract):
    rate, channels, samples = wav.getframerate(), wav.getnchannels(), wav.getnframes()
    if rate != RATE or channels not in (2, 3, 4) or wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
        raise ValueError("Unexpected input format")
    tracks = [Listener() for _ in range(channels)]
    ids, clock, blocks = [], [], []
    for offset in range(0, samples, 128 * NATIVE):
        count = min(samples - offset, 128 * NATIVE)
        buf = wav.readframes(count)
        if len(buf) != 2 * count * channels:
            raise ValueError("Incomplete WAV")
        frames = np.frombuffer(buf, dtype="<i2").reshape(-1, channels)[: count // NATIVE * NATIVE]
        for c, track in enumerate(tracks):
            chunks = np.ascontiguousarray(frames[:, c]).reshape(-1, NATIVE)
            for chunk in chunks:
                event = track.consume(chunk.tobytes())
                if event is None:
                    continue
                cut, values, audio = event
                ids.append((c, cut))
                clock.append(values)
                block = extract(audio)
                if block.shape != (4 * TICKS, 42) or not np.isfinite(block).all():
                    raise ValueError("Malformed acoustic window")
                blocks.append(block)
    order = sorted(range(len(ids)), key=ids.__getitem__)
    return {
        "ids": np.asarray(ids, np.int64).reshape(-1, 2)[order],
        "timing": np.asarray(clock, np.float32).reshape(-1, 16)[order],
        "frames": np.asarray(blocks, np.float32).reshape(-1, 4 * TICKS, 42)[order],
        "trace": np.array([list(t.trace) for t in tracks], np.uint8),
        "samples": samples,
    }


def raw(row):
    from adaptive_s2s.causal_prosody import extract_causal_frames

    decline_hidden(row)
    path = audio_path(row)
    if path.stat().st_size != row["bytes"] or digest(path) != row["audio"]:
        raise ValueError("Audio fingerprint mismatch")
    with wave.open(str(path)) as wav:
        return feed_wave(wav, lambda x: extract_causal_frames(x)[0])


def shuffle(features, ids, audio):
    if len(ids) != len(features):
        raise ValueError("Invalid event alignment")
    target = np.empty_like(features)
    for j, (channel, cut) in enumerate(ids):
        tag = f"{CONTROL}:{audio}:{channel}:{cut}".encode()
        order = np.random.default_rng(int.from_bytes(hashlib.sha256(tag).digest()[:8], "little")).permutation(
            TICKS
        )
        target[j] = features[j].reshape(TICKS, 4, 42)[order].reshape(-1, 42)
    return target


def pool(x, frames_per_tick):
    if x.ndim != 3 or x.shape[1] != TICKS * frames_per_tick or not np.isfinite(x).all():
        raise ValueError("Malformed tick stream")
    return np.concatenate(
        [x.mean(1), x.std(1), x[:, -4 * frames_per_tick :].mean(1), x[:, -frames_per_tick:].mean(1)], axis=1
    )


def load_encoder(name):
    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.causal_prosody import load_causal_student

    model_digest(name)
    model = load_causal_student(MODELS[name])[0] if name == "v5" else AffectRuntime.load(MODELS[name]).model
    if next(model.parameters()).device.type != "cpu":
        raise ValueError("CPU only")
    return model.eval()


def encoded(model, name, x, batch):
    import torch

    width = model.event_head.in_features if name == "v5" else model.cfg.width
    out = np.empty((len(x), width * 4), np.float32)
    with torch.inference_mode():
        for i in range(0, len(x), batch):
            a = torch.from_numpy(x[i : i + batch])
            ticks = model.encode_ticks(a) if name == "v5" else model.encode(a)[0]
            out[i : i + len(ticks)] = pool(ticks.numpy(), 1)
    return out


def extract(row, name, encoder, batch):
    decline_hidden(row)
    target = cache_path(row, name)
    front_path = cache_path(row, "raw")
    if name == "raw":
        front = ""
    else:
        if not cached(front_path, stamp(row, "raw")):
            raise ValueError("Missing or stale causal frames")
        front = digest(front_path)
    signature = stamp(row, name, front)
    if cached(target, signature):
        with np.load(target, allow_pickle=False) as data:
            return len(data["ids"]), True
    if name == "raw":
        data = raw(row)
        x = data["frames"]
    else:
        with np.load(front_path, allow_pickle=False) as f:
            data = {"ids": f["ids"]}
            x = f["frames"]
    shuffled = shuffle(x, data["ids"], row["audio"])
    if name == "raw":
        data.update(ordered=pool(x, 4), shuffled=pool(shuffled, 4))
    else:
        data.update(
            ordered=encoded(encoder, name, x, batch), shuffled=encoded(encoder, name, shuffled, batch)
        )
    save(target, signature, **data)
    return len(x), False


def classify(spans, channel, cut, recording_ms):
    horizon = SPEC["action"]["horizon_ms"]
    if cut + horizon > recording_ms:
        return "right_censored", None
    end = cut - SILENCE_MS
    stream = [x for x in spans if x[2] == channel]
    near = [x for x in stream if abs(x[1] - end) <= SPEC["action"]["end_tolerance_ms"] and x[1] <= cut]
    if len(near) != 1:
        return "no_unique_anchor", None
    cue = near[0]
    a, b, _, actor, act, word = cue
    if act not in ("complete", "incomplete", "backchannel", "wait"):
        return "unlabeled", None
    if any(x is not cue and x[0] < cut and x[1] > a for x in stream):
        return "collision", None
    future = [x for x in stream if cut <= x[0] < cut + horizon]
    if any(x[4] == "unlabeled" for x in future):
        return "uncertain_future", None
    resumes = any(x[3] == actor for x in future)
    return "scored", {
        "act": act,
        "return": resumes,
        "safe": act == "complete" and not resumes,
        "actor": actor,
        "word": word,
        "gap": cut - b,
        "duration": b - a,
    }


def outcomes(row, ids, samples):
    decline_hidden(row)
    labels = json.loads(audio_path(row).with_suffix(".labels").read_text())
    if (labels["annotation"], labels["audio"], labels["samples"], labels["rate"]) != (
        row["annotation"],
        row["audio"],
        samples,
        RATE,
    ):
        raise ValueError("Incorrect label provenance")
    if not all(
        0 <= x[2] < labels["channels"] and 0 <= x[0] < x[1] <= round(samples * 1000 / RATE)
        for x in labels["spans"]
    ):
        raise ValueError("Annotation outside recording")
    counts = Counter()
    result = []
    for channel, cut in ids.tolist():
        reason, case = classify(labels["spans"], channel, cut, samples * 1000 // RATE)
        counts[reason] += 1
        result.append(case)
    return counts, result


def execute(part, begin, stop, arms, batch):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if part not in ("train", "dev") or begin < 0:
        raise ValueError("Unapproved split")
    rows = read_manifest()[part][begin:stop]
    if not rows or batch < 1 or not all(fold(row["clip"]) == part for row in rows):
        raise ValueError("Empty or unapproved split")
    report = {
        "part": part,
        "begin": begin,
        "clips": len(rows),
        "batch": batch,
        "script_sha256": digest(Path(__file__)),
        "plan_sha256": digest(PLAN),
        "threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "audio_bytes": sum(x["bytes"] for x in rows),
        "channel_seconds": round(sum((x["bytes"] - 44) / (2 * RATE) for x in rows), 3),
        "arms": {},
    }
    for arm in arms:
        t = time.monotonic()
        model = None if arm == "raw" else load_encoder(arm)
        loaded = time.monotonic() - t
        num = hits = 0
        for j, row in enumerate(rows):
            count, hit = extract(row, arm, model, batch)
            num += count
            hits += hit
            if (j + 1) % 20 == 0:
                print(arm, part, j + 1, num, round(time.monotonic() - t, 3), flush=True)
        report["arms"][arm] = {
            "load_s": round(loaded, 4),
            "events": num,
            "cached": hits,
            "elapsed_s": round(time.monotonic() - t, 4),
            "disk_bytes": sum(cache_path(row, arm).stat().st_size for row in rows),
        }
        print(arm, report["arms"][arm], flush=True)
        del model
        gc.collect()
    counts, classes = Counter(), Counter()
    for row in rows:
        with np.load(cache_path(row, "raw"), allow_pickle=False) as data:
            c, items = outcomes(row, data["ids"], int(data["samples"]))
            counts.update(c)
            classes.update((x["act"] + "_" + str(int(x["safe"]))) for x in items if x)
    report.update(
        counts=counts,
        classes=classes,
        peak_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2),
    )
    print(json.dumps(report, sort_keys=True), flush=True)
    atomic(CACHE / f"run_{part}_{begin}_{len(rows)}_{'-'.join(arms)}.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["train", "dev"])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--arms", nargs="+", choices=["raw", *MODELS], default=["raw", *MODELS])
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    execute(args.part, args.start, args.stop, args.arms, args.batch)
