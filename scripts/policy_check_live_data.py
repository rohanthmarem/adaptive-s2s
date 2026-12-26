from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
from benchmark_policy_check_asr import pcm
from benchmark_policy_check_whisper import RESULTS as WHISPER_RESULTS
from benchmark_policy_check_whisper import sample
from policy_check_data import DATA, DEST, digest, read_split
from policy_check_hidden import CACHE, ROOT

from inkling_duplex.policy_planner import tokens

RESULTS = Path("experiments/policy/policy_check_live.json")
CROSS = Path("experiments/policy/policy_check_live_cross_protocol.json")
OUT = DEST / "live"
BUNDLE = ROOT / "live_with_events"
HEAD = CACHE / "bound_sbc.json"
BASE = Path("experiments/policy/check.json")
PROTOCOL = Path("experiments/policy/policy_check_live_protocol.json")


def sequence(key):
    return hashlib.sha256(key.encode()).digest()


def paired(key):
    return sequence(key)[1] < 32


def identifier(row):
    return sequence(row["key"]).hex()[:16]


def inventory():
    protocol = json.loads(PROTOCOL.read_text())
    locked, reference = protocol["deployment"], protocol["reference"]
    checks = [
        (BUNDLE / "ticks.onnx", locked["graph_sha256"]),
        (BUNDLE / "readout.pt", locked["readout_sha256"]),
        (HEAD, locked["sidecar_sha256"]),
        (BASE, locked["baseline_sha256"]),
        (WHISPER_RESULTS, reference["prior_whisper_sha256"]),
    ]
    if any(digest(path) != expected for path, expected in checks):
        raise ValueError("A predeclared input has changed")
    rows, metadata = read_split(DEST, "test")
    selected = sample(rows)
    if len(selected) != reference["n"] or metadata["sha256"] != reference["test_sha256"]:
        raise ValueError("Changed test membership")
    transcripts = json.loads(WHISPER_RESULTS.read_text())["transcript_cache_sha256"]
    for meeting, records in groupby(selected, key=lambda r: r["meeting"]):
        audio = DATA / "audio" / f"{meeting}.wav"
        path = DEST / "whisper" / f"{meeting}.json"
        if digest(path) != transcripts[meeting]:
            raise ValueError("Wrong reference ASR inputs")
        source = json.loads(path.read_text())["source"]
        if digest(audio) != source["pcm"]:
            raise ValueError("Captured speech changed")
        intervals = [(r["start"], r["end"]) for r in records]
        if source["intervals"] != [list(i) for i in intervals]:
            raise ValueError("Reference intervals changed")
    return selected, locked


def wave(row):
    return next(pcm(DATA / "audio" / f"{row['meeting']}.wav", [(row["start"], row["end"])]))


def assign_donors(rows):
    matched = {}
    groups = defaultdict(list)
    for row in rows:
        if row["usable"]:
            groups[row["speaker"], len(tokens(row["text"]))].append(row["key"])
    for keys in groups.values():
        if len(keys) > 1:
            keys.sort(key=sequence)
            matched.update(zip(keys, [*keys[1:], keys[0]], strict=True))
    return matched


def signals(out, record, *, full=False):
    path = out / "turns" / f"{identifier(record)}.npz"
    if digest(path) != record["signals_sha256"]:
        raise ValueError("Signals changed since FileSource replay")
    with np.load(path) as f:
        frames, hidden = f["frames"], f["hidden"]
    if len(hidden) != record["samples"] // 1280 or len(frames) != record["samples"] // 320:
        raise ValueError("Incomplete live signal")
    n = record["samples"] if full else record["check"]["speech_samples"]
    if not 0 <= n <= record["samples"]:
        raise ValueError("Speech endpoint outside saved turn")
    return frames[: n // 320], hidden[: n // 1280]
