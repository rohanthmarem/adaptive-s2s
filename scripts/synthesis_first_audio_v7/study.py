from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from scripts.synthesis_first_audio_v6.study import encode, fingerprint, sources as speaker_sources

from .guard import HERE, OUTPUT, PACKAGE, PLAN, ROOT, SPEC, bounds, utc, write

REGISTERED = "75945d56147863f7c286c3c48292c41e5dcf01d53270eb65b0e14e65f6c63eda"
REFERENCE = ROOT / PLAN["reference"]["path"]
FIXTURES = json.loads((REFERENCE / "spec.json").read_bytes())["fixtures"]
ORDER = PLAN["schedule"]
ROWS = HERE / "records.jsonl"
WORKERS = HERE / "workers.jsonl"
RESULT = HERE / "result.json"
LOCK = HERE / "lock.json"


def starts():
    index = 0
    for group in range(ORDER["group_count"]):
        backends = ORDER["backend_order"][group % len(ORDER["backend_order"])]
        arms = ORDER["arm_order"][group % len(ORDER["arm_order"])]
        for rank, backend in enumerate(backends):
            sequence = arms[::-1] if rank and ORDER["reverse_second_backend"] else arms
            for arm in sequence:
                yield dict(id=index, group=group, backend=backend, arm=arm)
                index += 1


def turns(worker):
    group = worker["group"]
    phases = ORDER["phase_ms"]
    for position, offset in enumerate(ORDER["case_offsets"]):
        yield worker | dict(
            position=position, case=(5 * group + offset) % len(FIXTURES),
            idle_ticks=ORDER["pre_gap_ticks"][position], phase_ms=phases[(group + position) % len(phases)],
        )


def schedule():
    return [job for worker in starts() for job in turns(worker)]


def sources():
    paths = [
        SPEC, ROOT / "tests/test_synthesis_first_audio_v7.py",
        REFERENCE / "records.jsonl", REFERENCE / "spec.json",
        *sorted(Path(__file__).parent.glob("*.py")),
        *(ROOT / "src/inkling_duplex" / (name + ".py") for name in ("synthesis_worker", "handoff", "engine")),
    ]
    return speaker_sources() | {str(p.resolve().relative_to(ROOT)): fingerprint(p) for p in paths}


def seal():
    jobs = schedule()
    if (fingerprint(SPEC) != REGISTERED
            or fingerprint(REFERENCE / "spec.json") != PLAN["reference"]["spec_sha256"]
            or fingerprint(REFERENCE / "records.jsonl") != PLAN["reference"]["rows_sha256"]):
        raise ValueError("V7 or its fixture reference changed")
    if len(jobs) != ORDER["total"] or sum(r["position"] == 0 for r in jobs) != ORDER["first"]:
        raise ValueError("Incomplete V7 schedule")
    return dict(sources=sources(), schedule=hashlib.sha256(encode(jobs)).hexdigest(), rows=len(jobs))


def require_slot():
    start, end, _ = bounds("measure")
    if (not start <= utc() < end or os.environ.get("SYNTHESIS_V7_PARENT") != str(os.getppid())
            or os.environ.get("SYNTHESIS_V7_LOCK") != fingerprint(LOCK) or json.loads(LOCK.read_bytes()) != seal()):
        raise RuntimeError("Expected a sealed V7 measurement under the active reservation")


def measure(session):
    red = json.loads((HERE / "red.json").read_bytes())
    green = json.loads((HERE / "green.json").read_bytes())
    if (red["commands"][0]["status"] != 1 or green["failure"] is not None
            or green["commands"][0]["status"] != 0 or not json.loads((HERE / "accounts.json").read_bytes())["valid"]):
        raise ValueError("Missing successful checks or preflight")
    if any(p.exists() for p in (ROWS, WORKERS, LOCK, RESULT, OUTPUT)):
        raise ValueError("A V7 attempt already exists")
    write(LOCK, seal())
    home = OUTPUT / "home"
    home.mkdir(parents=True, mode=0o700)
    session.env.update(HOME=str(home), HF_HOME=str(home / "hf"), SYNTHESIS_V7_LOCK=fingerprint(LOCK))
    print("V7 sealed", fingerprint(LOCK), flush=True)
    for worker in starts():
        session.python(f"worker-{worker['id']}-{worker['backend']}{worker['arm']}", PACKAGE + ".render", worker["id"])
        if (worker["id"] + 1) % 6 == 0:
            print("V7 starts finished", worker["id"] + 1, flush=True)
    if seal() != json.loads(LOCK.read_bytes()):
        raise ValueError("Workload changed during V7")
    session.python("score", PACKAGE + ".score")
    session.check()
