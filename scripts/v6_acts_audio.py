import argparse
import fcntl
import hashlib
import json
import os
import tempfile
from os import getpid
from pathlib import Path
from time import monotonic

import numpy as np

from scripts import v6_acts_clean as clean
from scripts import v6_aeq_listen as aeq
from scripts.v6_cache import digest
from scripts.v6_perceived_strength_features import contour
from scripts.v6_prosem import committed as pin
from scripts.v6_rav_ratings_data import committed, write_once

HOME = clean.HOME
LEDGER = clean.PLAN.with_name("acts_audio.json")
SAMPLES = clean.source.SAMPLES
WIDTH = 24
LAYOUT = {
    "views": ("f4", 3, 5, 192),
    "logits": ("f4", 3, 3, 8),
    "prosody": ("f4", 20),
    "frames": ("u1", 32),
}


def binding():
    inputs = clean.sealed()
    facts = {
        "samples": inputs["files"]["mono.f32"],
        "conversion": pin(clean.LEDGER),
        "listener": aeq._pins(),
        "runtime": aeq._runtime(),
        "capture": pin(Path("scripts/v6_acts_audio.py")),
        "contour": pin(Path("scripts/v6_perceived_strength_features.py")),
    }
    return hashlib.sha256(json.dumps(facts, sort_keys=True).encode()).hexdigest()


def listener():
    reader, model = aeq._listener("gated")
    return reader.model, model


def acoustic(wave):
    from adaptive_s2s.causal_prosody import extract_causal_frames

    state = None
    frames = np.empty((48, 42), "<f2")
    for i, chunk in enumerate(wave.reshape(12, 1280)):
        current, _, state = extract_causal_frames(chunk, state)
        frames[4 * i : 4 * i + 4] = current
    result, ok = contour(frames, SAMPLES)
    if not ok:
        raise ValueError("Incomplete acoustic window")
    return result.astype("<f4"), np.frombuffer(
        hashlib.sha256(frames).digest(), np.uint8
    )


def record(source, model, indices, valid):
    values = {
        k: np.zeros((len(indices), *shape), dtype)
        for k, (dtype, *shape) in LAYOUT.items()
    }
    for row, i in enumerate(indices):
        if not valid[i]:
            continue
        source.seek(int(i) * SAMPLES * 4)
        wave = np.fromfile(source, "<f4", SAMPLES)
        if len(wave) != SAMPLES or not np.isfinite(wave).all():
            raise ValueError("Invalid 960 ms window")
        turn = model.stream()
        for time, chunks in enumerate(wave.reshape(3, 4, 1280)):
            for chunk in chunks:
                turn.push(chunk)
            values["views"][row, time] = turn.vector().reshape(5, 192)
            values["logits"][row, time] = turn.scores().numpy()
        values["prosody"][row], values["frames"][row] = acoustic(wave)
    return values


def meta(key):
    return np.load(HOME / "inputs" / (key + ".npy"), allow_pickle=False)


def ranges(n):
    return [range(i, min(n, i + WIDTH)) for i in range(0, n, WIDTH)]


def edges(valid, block):
    use = np.flatnonzero(valid[block.start : block.stop])
    return use if len(use) <= 2 else use[[0, -1]]


def files(stage):
    root = HOME / stage
    if root.is_symlink():
        raise ValueError("Linked feature root")
    if not root.exists():
        return []
    paths = sorted(root.iterdir())
    for i, path in enumerate(paths):
        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_size > 1_000_000
            or path.name != f"{i * WIDTH:05d}-{digest(path)}.npz"
        ):
            raise ValueError("Changed, reordered or incomplete feature blocks")
    return paths


def save(stage, start, arrays):
    root = HOME / stage
    root.mkdir(exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        file = Path(tmp) / "batch.npz"
        np.savez(file, **arrays)
        os.link(file, root / f"{start:05d}-{digest(file)}.npz")


def read(path, identity, model, block):
    with np.load(path, allow_pickle=False) as archive:
        values = dict(archive)
    previous = values.pop("model").item()
    pid = values.pop("pid").item()
    if (
        values.pop("binding").item() != identity
        or type(pid) is not int
        or pid <= 0
        or values.pop("start").item() != block.start
        or not isinstance(previous, str)
        or len(previous) != 64
        or (model is not None and model != previous)
    ):
        raise ValueError("Changed acoustic capture identity")
    return values, previous, pid


def check(values, valid):
    if set(values) != set(LAYOUT):
        raise ValueError("Unexpected acoustic tensors")
    for k, (dtype, *tail) in LAYOUT.items():
        x = values[k]
        if (
            x.dtype != np.dtype(dtype)
            or x.shape != (len(valid), *tail)
            or not np.isfinite(x).all()
            or x[~valid].any()
        ):
            raise ValueError("Invalid capture tensor")
    if (~values["views"][valid].any(axis=-1)).any() or (
        ~values["frames"][valid].any(axis=-1)
    ).any():
        raise ValueError("Absent acoustic signal")


def audit(identity, valid, require_replay=False):
    blocks = ranges(len(valid))
    captured = files("capture")
    replays = files("replay")
    if (
        len(captured) != len(blocks)
        or len(replays) > len(blocks)
        or require_replay
        and len(replays) != len(blocks)
    ):
        raise ValueError("Incomplete acoustic capture or replay")
    distinct = {"frames": set(), "views": set()}
    model = None
    replayed = 0
    for j, block in enumerate(blocks):
        values, model, pid = read(captured[j], identity, model, block)
        active = valid[block.start : block.stop]
        check(values, active)
        for k, seen in distinct.items():
            for row in values[k][active]:
                key = hashlib.sha256(row).digest()
                if key in seen:
                    raise ValueError(f"Acoustic collision in {k}")
                seen.add(key)
        if j < len(replays):
            proof, _, other = read(replays[j], identity, model, block)
            sample = edges(valid, block)
            if (
                other == pid
                or set(proof) != {"capture", "rows"}
                or proof["capture"].item() != digest(captured[j])
                or not np.array_equal(proof["rows"], sample)
            ):
                raise ValueError("Inconsistent replay proof")
            replayed += len(sample)
    return {
        "study": "P54C",
        "binding": identity,
        "model": model,
        "rows": len(valid),
        "usable": int(valid.sum()),
        "per_block": WIDTH,
        "replayed": replayed,
        "distinct": {key: len(seen) for key, seen in distinct.items()},
        "capture": [digest(path) for path in captured],
        "replay": [digest(path) for path in replays],
    }


def work(replay, seconds):
    if type(seconds) is not int or not 1 <= seconds <= 3600:
        raise ValueError("Expected finite capture budget")
    deadline = monotonic() + seconds
    with (HOME / ".listener.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if LEDGER.exists() or LEDGER.is_symlink():
            raise FileExistsError("Capture already sealed")
        identity = binding()
        valid = meta("valid")
        blocks = ranges(len(valid))
        if replay:
            audit(identity, valid)
        captured = files("capture")
        done = len(files("replay")) if replay else len(captured)
        if len(captured) > len(blocks):
            raise ValueError("Extra acoustic blocks")
        if done == len(blocks):
            audit(identity, valid, require_replay=replay)
            return
        model, weights = listener()
        if not replay:
            for path, block in zip(captured, blocks):
                values, _, _ = read(path, identity, weights, block)
                check(values, valid[block.start : block.stop])
        with (HOME / "inputs" / "mono.f32").open("rb") as source:
            for j in range(done, len(blocks)):
                if monotonic() >= deadline:
                    break
                block = blocks[j]
                stamp = {
                    "binding": identity,
                    "model": weights,
                    "pid": getpid(),
                    "start": block.start,
                }
                if replay:
                    values, _, pid = read(captured[j], identity, weights, block)
                    if pid == getpid():
                        raise ValueError("Fresh process required")
                    sample = edges(valid, block)
                    other = record(source, model, sample + block.start, valid)
                    if any(
                        v[sample].tobytes() != other[k].tobytes()
                        for k, v in values.items()
                    ):
                        raise ValueError("Acoustic replay mismatch")
                    save(
                        "replay",
                        block.start,
                        stamp | {"rows": sample, "capture": digest(captured[j])},
                    )
                else:
                    values = record(source, model, block, valid)
                    check(values, valid[block.start : block.stop])
                    save("capture", block.start, stamp | values)
                print(
                    "replay" if replay else "capture",
                    j + 1,
                    "of",
                    len(blocks),
                    flush=True,
                )


def seal(verify=False):
    identity = binding()
    proof = audit(identity, meta("valid"), require_replay=True)
    if verify:
        if proof != committed(LEDGER):
            raise ValueError("Different acoustic ledger")
    else:
        write_once(LEDGER, proof)
    print(proof["usable"], proof["replayed"], proof["distinct"], digest(LEDGER))


def fingerprint(split):
    if split not in clean.source.SPLITS:
        raise ValueError("Unknown speech split")
    proof = committed(LEDGER)
    if (
        proof["study"] != "P54C"
        or proof["binding"] != binding()
        or len(proof["capture"]) != len(ranges(proof["rows"]))
        or len(proof["replay"]) != len(proof["capture"])
    ):
        raise ValueError("Unverified speech capture")
    for key in ("capture", "replay"):
        if [digest(p) for p in files(key)] != proof[key]:
            raise ValueError("Changed speech capture")
    return pin(LEDGER)


def selected(split):
    fingerprint(split)
    actor = meta("actor")
    return actor < 210 if split == "train" else actor >= 210


def frozen(x):
    x.flags.writeable = False
    return x


def bank(split):
    keep = selected(split)
    result = {k: meta(k)[keep] for k in ("actor", "phrase", "id", "valid")}
    proof = committed(LEDGER)
    for k in ("views", "logits", "prosody"):
        dtype, *tail = LAYOUT[k]
        result[k] = np.empty((int(keep.sum()), *tail), dtype)
    pos = 0
    for path, block in zip(files("capture"), ranges(len(keep)), strict=True):
        rows = keep[block.start : block.stop]
        stop = pos + int(rows.sum())
        values, _, _ = read(path, proof["binding"], proof["model"], block)
        for k in ("views", "logits", "prosody"):
            result[k][pos:stop] = values[k][rows]
        pos = stop
    return {k: frozen(x) for k, x in result.items()}


def targets(split):
    keep = selected(split)
    return {k: frozen(meta(k)[keep]) for k in ("id", "act")}


def native(split):
    keep = selected(split)
    return frozen(meta("native")[keep])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["capture", "replay", "seal", "verify"])
    cli.add_argument("--seconds", type=int)
    args = cli.parse_args()
    if args.stage in ("capture", "replay"):
        work(args.stage == "replay", args.seconds)
    else:
        if args.seconds is not None:
            cli.error("Budget is only for feature extraction")
        seal(args.stage == "verify")
