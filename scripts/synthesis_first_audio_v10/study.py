from __future__ import annotations

import hashlib
import hmac
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from scripts.synthesis_first_audio_v6.guard import ROOT, THREAD_LIMITS, utc, write

from .score import summarize

HERE = ROOT / "experiments/synthesis/first_audio_v10"
OUTPUT = ROOT / "out/synthesis/first_audio_v10"
PRIOR = ROOT / "experiments/decode/live_asr/gamma/cadence_paired_exploratory"
PREPARED = ROOT / "out/decode/live_asr/gamma/cadence_paired_exploratory/prepare"
REGISTRATION = HERE / "registration.json"
ORDER = ((0, "stock"), (0, "tap"), (1, "tap"), (1, "stock"))
PACKAGE = "scripts.synthesis_first_audio_v10"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mask(key, value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    return hmac.digest(key, payload, "sha256").hex()


def evidence():
    prior = PRIOR / "paired.json"
    if digest(prior) != "f838384930a3e4420a028bc75c8035c8f4ed4c490a0b0f07700e14d1c307a318":
        raise ValueError("Changed original stock reference")
    return read(prior)


def seal():
    registration = digest(REGISTRATION)
    if registration != os.environ.get("SYNTHESIS_V10_REGISTRATION"):
        raise ValueError("Missing approved registration")
    sources = read(REGISTRATION)["sources"]
    for name, expected in sources.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Changed registered source {name}")
    if read(HERE / "spec.json")["order"] != [list(r) for r in ORDER]:
        raise ValueError("Changed worker order")
    return registration


def window(stage):
    if stage not in ("synthetic", "measure"):
        raise ValueError("Unknown V10 stage")
    grant = read(HERE / (stage + "_window.json"))
    start, end = (datetime.fromisoformat(grant[k]) for k in ("start", "end"))
    seconds, cap = (540, 1920) if stage == "measure" else (195, 200)
    if (grant["stage"] != stage or grant["registration"] != digest(REGISTRATION)
            or any(t.tzinfo != timezone.utc for t in (start, end))
            or not 0 < (end - start).total_seconds() <= seconds):
        raise ValueError("Invalid V10 grant")
    return start, end, cap


def require_worker(index):
    start, end, _ = window("measure")
    if (not start <= utc() < end or index not in range(len(ORDER))
            or os.environ.get("SYNTHESIS_V10_PARENT") != str(os.getppid())
            or os.getpgrp() != os.getpid() or os.getpriority(os.PRIO_PROCESS, 0) != 19
            or any(os.environ.get(k) != "1" for k in THREAD_LIMITS)
            or os.environ.get("ONNX_PROVIDER") != "CPUExecutionProvider" or os.environ.get("HF_HUB_OFFLINE") != "1"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != "" or (OUTPUT / f"{index}.jsonl").exists()
            or (HERE / "measure.json").exists() or read(HERE / "measure_start.json")["registration"] != seal()
            or not read(HERE / "accounts.json")["valid"]):
        raise SystemExit("Expected exclusive offline V10 worker")


def score():
    by_arm = {"tap": [], "stock": []}
    workers = []
    for i, (block, arm) in enumerate(ORDER):
        entry = read(OUTPUT / f"{i}.json")
        journal = OUTPUT / f"{i}.jsonl"
        rows = [json.loads(line) for line in journal.read_text().splitlines()]
        if (entry["arm"] != arm or entry["block"] != block or digest(journal) != entry["journal_sha256"]
                or len(rows) != 18 or entry["peak_mib"] >= 1920
                or entry["runtime"] != evidence()["data"]["workers"][0]["runtime"]
                or sum(r["samples"] for r in rows) != evidence()["panel"]["block_samples"][block]):
            raise ValueError("Changed worker receipt or incomplete observation")
        by_arm[arm].extend(rows)
        workers.append(entry)
    return summarize(**by_arm) | {
        "workers": workers, "registration": seal(), "observation_source": digest(PRIOR / "paired.json"),
        "total_worker_cpu_ms": sum(w["process_cpu_ms"] for w in workers),
        "total_worker_wall_ms": sum(w["process_wall_ms"] for w in workers),
    }
