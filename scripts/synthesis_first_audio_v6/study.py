from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .guard import HERE, MODULE, ROOT, write

OUTPUT = ROOT / "out/synthesis/first_audio_v6"
SPEC = HERE / "spec.json"
PLAN = json.loads(SPEC.read_bytes())
ROWS = HERE / "records.jsonl"
RESULT = HERE / "result.json"
LOCK = HERE / "lock.json"
ARM_PAIRS = {"A": "AB", "C": "CD"}
RATE = PLAN["measurement"]["rate"]
BLOCK = PLAN["measurement"]["block"]
PERIOD_NS = 1_000_000_000 * BLOCK // RATE


def fingerprint(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def schedule():
    order = PLAN["order"]
    n = len(PLAN["fixtures"])
    for repeat, backends in enumerate(order["backend"]):
        indices = [(i + 3 * repeat) % n for i in range(n)]
        if repeat % 2:
            indices.reverse()
        for backend in backends:
            for index in indices:
                direction = 1 if (index + repeat) % 2 == 0 else -1
                for arm in ARM_PAIRS[backend][::direction]:
                    yield dict(case=index, repeat=repeat, arm=arm, backend=backend,
                               phase_ms=order["phase_ms"][repeat], trim=order["trim"][repeat])


def sources():
    files = [
        SPEC, ROOT / "tests/test_synthesis_first_audio_v6.py",
        *sorted(Path(__file__).parent.glob("*.py")),
        ROOT / "experiments/synthesis/first_audio_v3/design.json",
        ROOT / "scripts/synthesis_first_audio_v3/protocol.py",
        ROOT / "scripts/synthesis_first_audio_v3/publication.py",
        ROOT / "experiments/synthesis/fourier_groups/design.json",
        ROOT / "scripts/synthesis_first_audio_v3/secondary.py",
        ROOT / "scripts/synthesis_first_audio_v3/__main__.py",
        ROOT / "scripts/synthesis_fourier/guard.py",
        ROOT / "scripts/synthesis_fourier/study.py",
        ROOT / "scripts/build_synthesis_cpu.py",
        ROOT / "scripts/synthesis_fast/guard.py",
        ROOT / "scripts/v6_delivery_call.py", ROOT / "scripts/v6_audio_call.py", ROOT / "scripts/v6_call.py",
    ]
    for package, names in (
        ("adaptive_s2s", ("tts", "types", "config", "textutil")),
        ("inkling_duplex", ("speech", "synthesis_head", "synthesis_fourier", "live", "phrases",
                            "endpoint_audio", "interruption", "turns")),
    ):
        files.extend(ROOT / "src" / package / (name + ".py") for name in names)
    return {str(file.resolve().relative_to(ROOT)): fingerprint(file) for file in files}


def freeze():
    if json.loads((HERE / "green.json").read_bytes())["failure"] is not None:
        raise ValueError("Missing successful speaker checks")
    if json.loads((HERE / "red.json").read_bytes())["commands"][0]["status"] != 1:
        raise ValueError("Missing pre-implementation failure")
    jobs = list(schedule())
    if (len(jobs) != PLAN["order"]["warm"] or len(set((r["case"], r["repeat"], r["arm"]) for r in jobs)) != len(jobs)
            or set(r["arm"] for r in jobs) != set(PLAN["arms"])):
        raise ValueError("Unbalanced study")
    lock = dict(sources=sources(), schedule=hashlib.sha256(encode(jobs)).hexdigest(), rows=len(jobs))
    write(LOCK, lock)
    return lock


def check_lock():
    lock = json.loads(LOCK.read_bytes())
    if lock["sources"] != sources() or lock["schedule"] != hashlib.sha256(encode(list(schedule()))).hexdigest():
        raise ValueError("Unsealed study change")
    return lock


def measure(guard):
    if ROWS.exists() or RESULT.exists() or OUTPUT.exists():
        raise ValueError("Prior evidence retained")
    lock = freeze()
    status = guard.command("accounts", ["colab-pool", "status"], capture=True)
    for prefix in ("  mac ", "  vm ", "  Memory"):
        line = next((s for s in status.splitlines() if s.startswith(prefix)), None)
        if line is None:
            raise ValueError("Account status incomplete")
        print("|".join(line.split("|")[:2]), flush=True)
    OUTPUT.mkdir(parents=True)
    home = OUTPUT / "home"
    home.mkdir(mode=0o700)
    guard.env["HOME"] = str(home)
    guard.env["SYNTHESIS_V6_LOCK"] = fingerprint(LOCK)
    print("Sealed speaker study", guard.env["SYNTHESIS_V6_LOCK"], lock["rows"], flush=True)
    for repeat, backends in enumerate(PLAN["order"]["backend"]):
        for backend in backends:
            guard.python(f"{repeat}-{backend}", MODULE + ".render", repeat, backend)
    check_lock()
    guard.python("readout", MODULE + ".score")
    guard.check()


def require_slot():
    from .guard import WINDOWS, moment, utc

    start, end, _ = WINDOWS["measure"]
    if (not moment(start) <= utc() < moment(end)
            or os.environ.get("SYNTHESIS_V6_PARENT") != str(os.getppid())
            or os.environ.get("SYNTHESIS_V6_LOCK") != fingerprint(LOCK)):
        raise RuntimeError("An active supervised V6 measurement is required")
    check_lock()
