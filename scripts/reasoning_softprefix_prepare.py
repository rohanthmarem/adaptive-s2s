import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts import reasoning_softprefix as runner
from scripts import reasoning_softprefix_data as data
from scripts import reasoning_softprefix_lock as lock
from scripts import v6_gated_timing as timing
from scripts import v6_reply_corpus as cohort

require = lock.require
CORRECTION = lock.RECORDS / "softprefix_prepare.json"
PIN = "35f6b7efa9e3be3b72c976220fed9efec3d4f42b94ced36654d7385cdc109669"


def registration():
    lock.committed(CORRECTION, PIN)
    spec = json.loads(CORRECTION.read_bytes())
    for name, expected in spec["prior"].items():
        lock.committed(lock.record(name), expected)
    dependencies = (
        Path("scripts/reasoning_softprefix_prepare.py"),
        Path("tests/test_reasoning_softprefix_prepare.py"),
        Path("scripts/v6_gated_timing.py"),
        Path("scripts/v6_gated_lineage.py"),
    )
    return spec["correction"]["extra_inputs"], {
        str(path): lock.committed(path) for path in dependencies
    }


def verify_listener(expected, extra):
    require(
        set(extra) == {"lineage", "timing"}
        and all(expected.get(k) == v for k, v in extra.items())
        and timing.validate() == expected,
        "Frozen listener or timing identity changed",
    )


def extract(listener, split, clips, proxy, seen, expected):
    valid = proxy[..., -3] > 0
    values = np.zeros((*valid.shape, 964), np.float32)
    trace = np.zeros((*valid.shape, 8), np.float32)
    hashes, times = [], []
    max_error = 0.0
    for i, row in enumerate(clips):
        wave, sha = data.pcm(row)
        hashes.append(sha)
        start = time.monotonic()
        x, y = data.capture(listener, wave)
        times.append(time.monotonic() - start)
        require(len(x) == valid[i].sum() and y.shape == (len(x), 8), "Incorrect slot count")
        error = abs(x[:, -4:] - proxy[i, valid[i], -4:]).max()
        require(error <= 1e-5, "G960 and continued384 have different clocks")
        max_error = max(max_error, float(error))
        values[i, valid[i]], trace[i, valid[i]] = x, y
        for key, matrix in (("g960", x[:, :-4]), ("g8", y)):
            signature = hashlib.sha256(matrix.tobytes()).digest()
            require(signature not in seen[key], "Duplicate active listener sequence")
            seen[key].add(signature)
        if (i + 1) % 64 == 0:
            print(split, i + 1, "clips", flush=True)
    require(cohort.fingerprint(hashes) == expected["pcm_order"], "Feature waveforms changed")
    packed = {"g960": values, "g8": trace, "valid": valid}
    return packed, {
        "clips": len(times), "ticks": expected["total_ticks"], "slots": int(valid.sum()),
        "seconds": sum(times), "ms_per_tick": 1000 * sum(times) / expected["total_ticks"],
        "clip_seconds_p50_p95": np.quantile(times, [0.5, 0.95]).tolist(),
        "clock_max_abs": max_error, "pcm_order": expected["pcm_order"],
    }


def prepare():
    extra, pins = registration()
    audit = lock.read("audit")
    refs = lock.references()
    panels = data.inventory()
    require(
        not lock.record("inputs").exists()
        and not any((data.PACKS / name).exists() for name in data.FEATURES),
        "A prefix capture already exists",
    )
    verify_listener(refs["wf_stream_test"]["inputs"], extra)
    start = time.monotonic()
    listener = timing.replay.build("gated", timing.replay.reader("gated"))
    load_seconds = time.monotonic() - start
    seen = {"g960": set(), "g8": set()}
    files, results = {}, {}
    for split in ("train", "test"):
        panel = panels[split]
        proxy = data.load_input(f"{split}_proxy.npz", audit["files"])["continued"]
        packed, results[split] = extract(
            listener, split, panel["clips"], proxy, seen, refs["reply_inputs"]["inputs"][split]
        )
        name = f"{split}_features.npz"
        files[name] = data.archive(name, packed)
        if split == "test":
            kept = data.load_input("test_language.npz", audit["files"])
            fixed = data.swap_pack(packed["g960"], packed["valid"], kept, panel["pairs"])
            files["fixed_swap.npz"] = data.archive("fixed_swap.npz", fixed)
    verify_listener(refs["wf_stream_test"]["inputs"], extra)
    require(
        set(files) == set(data.FEATURES) and registration() == (extra, pins),
        "Unexpected feature pack or changed preparation source",
    )
    return {
        "load_seconds": load_seconds,
        "measured": results,
        "files": files | audit["files"],
        "correction": PIN,
        "preparation": pins,
    }


def main():
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--start", required=True)
    cli.add_argument("--until", required=True)
    cli.add_argument("--blocked", action="append", default=[])
    args = cli.parse_args()
    lock.one_thread()
    until = runner.window(args.start, args.until, args.blocked, time.time())
    with lock.host_guard(until):
        runner.pool_status()
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        lock.publish("inputs", prepare())
        print("peak host MiB", round(lock.peak() / 1024**2, 2), flush=True)


if __name__ == "__main__":
    main()
