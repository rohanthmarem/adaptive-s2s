from __future__ import annotations

import hashlib
import json
from pathlib import Path

BASE = Path("experiments/decode/live_asr/gamma/pool_continuation")
RAW = Path("out/decode/live_asr/gamma/pool_continuation/work/pilot")
ROOT = BASE.with_name("pool_partial")
SOURCE = Path("scripts/decode_live_asr_gamma/pool_partial")
FILES = {
    "build.json": "e67ac748f2cbdad04c15fcb0f08d362035618749",
    "build.valid.json": "73cf0f6a40447a183bcc3910b98ee42cb451ca94",
    "pilot.attempt.json": "82ec93c0f04e0e5d686f36e5602d5d9cb620de41",
    "pilot.failure.json": "61edb2105ef6b89ea74eb377095d360faf47ef28",
    "pilot.startup.json": "31c0dd896d150e7b6217e6a6f04748cc702be86a",
}
ORDER = [(-1, "wheel", 36), (0, "native", 18), (-1, "shared", 36), (1, "native", 0)]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def checked(path, digest):
    data = path.read_bytes()
    if len(digest) == 40:
        value = hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()
    else:
        value = hashlib.sha256(data).hexdigest()
    require(value == digest, "Changed evidence " + path.name)
    return data


def read(path, digest):
    return json.loads(checked(path, digest))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_samples(log):
    g = log["resource"]
    require(
        g["pressure"] == 1 and g["initial_swapouts"] == g["swapouts"] and g["growth_mib"] == 0
        and g["stable_s"] >= 10 and g["min_free_mib"] >= 800
        and g["launch_available_gib"] >= 9.9 and g["available_gib"] >= 8.9
        and g["launch_file_backed_gib"] >= 5.3 and g["min_file_backed_gib"] >= 4
        and log["stop"] is None,
        "Original resource guard failed",
    )


def records(checkpoint):
    files = {name: read(BASE / name, digest) for name, digest in FILES.items()}
    binding = files["pilot.startup.json"]
    seal = read(RAW / "seal.json", binding["seal_sha256"])
    failure, attempt = files["pilot.failure.json"], files["pilot.attempt.json"]
    require(
        seal["attempt"] == failure["attempt"] == binding["attempt_sha256"] == sha(BASE / "pilot.attempt.json")
        and sha(BASE / "pilot.failure.json") == binding["failure_sha256"]
        and attempt["predecessor"] == sha(BASE / "build.valid.json")
        and files["build.valid.json"]["result"] == sha(BASE / "build.json")
        and failure["decision"] is None and failure["child"]["function"] == "verify_start"
        and not (BASE / "pilot.valid.json").exists() and not (BASE / "pilot.json").exists()
        and failure["observations"] == {"-1_wheel.jsonl": 36, "-1_shared.jsonl": 36, "0_native.jsonl": 18}
        and attempt["order"] == [[b, arm] for b, arm, _ in ORDER],
        "Unexpected completion or decision",
    )
    build = files["build.json"]["data"]["build"]
    retained, metadata = {}, []
    prior = None
    for (block, arm, n), start, log in zip(ORDER, binding["startup"], failure["logs"], strict=True):
        checkpoint()
        stem = RAW / f"{block}_{arm}"
        mode = {"wheel": None, "native": 1, "shared": 2}[arm]
        observed = read(stem.with_suffix(".startup.json"), start["sha256"])
        require(
            observed == {k: start[k] for k in ("block", "arm", "mode", "threads")}
            and observed["mode"] == mode and start["windows"] == n
            and block == start["block"] == log["block"] and arm == start["arm"] == log["arm"]
            and log["status"] == int(n == 0) and (not prior or prior <= log["start"]),
            "Unexpected launch boundary",
        )
        prior = log["end"]
        verify_samples(log)
        receipt = {k: log[k] for k in ("arm", "block", "start", "end", "cpu_s", "wall_s", "status")}
        receipt.update(windows=n, mode=mode, threads_start=observed["threads"], expected=start["expected"])
        raw_path, journal = stem.with_suffix(".json"), stem.with_suffix(".jsonl")
        if not n:
            require(
                start["threads"] == 27 and start["expected"] == 26 and not raw_path.exists() and not journal.exists(),
                "Unexpected fourth-worker observations",
            )
        else:
            raw = read(raw_path, log["worker_sha256"])
            expected = build["stock"] if arm == "wheel" else build["library"]
            lines = checked(journal, raw["journal_sha256"]).splitlines()
            require(
                start["threads"] == start["expected"] == raw["startup"]["threads"]
                and raw["runtime"] == {"arm": "stock", "library": expected, "ort": build["ort"],
                                        "probe": mode, "marker": None}
                and raw["block"] == block and raw["arm"] == arm and log["peak_mib"] < 2016
                and len(raw["primary"]) == len(lines) == n
                and all(json.loads(line) == row for line, row in zip(lines, raw["primary"], strict=True)),
                "Unverified observation",
            )
            receipt.update(startup=raw["startup"], peak_mib=log["peak_mib"], worker_sha256=log["worker_sha256"])
            retained[arm] = raw["primary"]
        metadata.append(receipt)
    return retained, metadata
