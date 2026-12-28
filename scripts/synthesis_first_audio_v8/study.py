from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from scripts.synthesis_first_audio_v7.study import encode, fingerprint, sources as previous_sources

from .guard import HERE, OUTPUT, PACKAGE, PLAN, ROOT, SPEC, bounds, utc, write

REGISTERED = "6dfb2941dd49041120e66a66e15f3b54d7190e5491a8a04e305474c2e6c82fc2"
ORDER = PLAN["schedule"]
REFERENCE = PLAN["reference"]
PANEL = HERE / "panel.json"
ROWS = HERE / "records.jsonl"
WORKERS = HERE / "workers.jsonl"
RESULT = HERE / "result.json"
LOCK = HERE / "lock.json"


def starts():
    orders = ORDER["order"]
    for pair in range(ORDER["cases"]):
        for rank, arm in enumerate(orders[pair % len(orders)]):
            yield dict(id=2 * pair + rank, pair=pair, arm=arm)


def turns(worker):
    phases = ORDER["phase_ms"]
    for pos, offset in enumerate(ORDER["positions"]):
        yield worker | dict(
            position=pos, case=(7 * worker["pair"] + offset) % ORDER["cases"],
            phase_ms=phases[(worker["pair"] + pos) % len(phases)],
        )


def schedule():
    return [job for worker in starts() for job in turns(worker)]


def seal():
    prior = HERE.parent / "first_audio_v7"
    inputs = {
        SPEC: REGISTERED,
        prior / "spec.json": REFERENCE["prior_spec"],
        prior / "result.json": REFERENCE["prior_result"],
        ROOT / REFERENCE["data"]: REFERENCE["data_sha256"],
        ROOT / REFERENCE["groups"]: REFERENCE["groups_sha256"],
    }
    if any(fingerprint(path) != value for path, value in inputs.items()):
        raise ValueError("V8 registration, source traces or V7 evidence changed")
    packages = ROOT / ".venv/lib/python3.12/site-packages"
    paths = [
        packages / "phonemizer/phonemize.py", packages / "phonemizer/backend/espeak/api.py",
        packages / "kokoro_onnx/tokenizer.py", packages / "kokoro_onnx/__init__.py",
        packages / "onnxruntime/capi/onnxruntime_inference_collection.py",
        *inputs, PANEL, ROOT / REFERENCE["development"], ROOT / "tests/test_synthesis_first_audio_v8.py",
        *sorted(Path(__file__).parent.glob("*.py")),
        *(ROOT / "scripts" / (name + ".py") for name in ("synthesis_schedule", "spoken_reasoning", "spoken_reasoning_numbers")),
        *(ROOT / "src/inkling_duplex" / (name + ".py") for name in ("synthesis_prepared", "phrases", "llm")),
    ]
    sources = previous_sources() | {str(p.absolute().relative_to(ROOT)): fingerprint(p) for p in paths}
    jobs = schedule()
    if len(jobs) != ORDER["total"] or sum(j["position"] == 0 for j in jobs) != ORDER["first"]:
        raise ValueError("Missing scheduled V8 turns")
    return dict(sources=sources, schedule=hashlib.sha256(encode(jobs)).hexdigest(), rows=len(jobs))


def require_slot():
    start, end, _ = bounds("measure")
    if (not start <= utc() < end or os.environ.get("SYNTHESIS_V8_PARENT") != str(os.getppid())
            or os.environ.get("SYNTHESIS_V8_LOCK") != fingerprint(LOCK) or json.loads(LOCK.read_bytes()) != seal()):
        raise RuntimeError("Expected the sealed V8 workload under the active reservation")


def measure(session):
    red = json.loads((HERE / "red.json").read_bytes())
    green = json.loads((HERE / "green.json").read_bytes())
    if (not red.get("expected_red") or red["failure"] or green["failure"] or green["commands"][0]["status"]
            or not json.loads((HERE / "accounts.json").read_bytes())["valid"]):
        raise ValueError("V8 requires the targeted red, green and account status")
    if any(p.exists() for p in (ROWS, WORKERS, LOCK, RESULT, OUTPUT)):
        raise ValueError("V8 already attempted")
    locked = seal()
    if green["seal"] != locked:
        raise RuntimeError("V8 changed after the green checks")
    write(LOCK, locked)
    home = OUTPUT / "home"
    home.mkdir(parents=True, mode=0o700)
    session.env.update(HOME=str(home), HF_HOME=str(home / "hf"), SYNTHESIS_V8_LOCK=fingerprint(LOCK))
    print("V8 sealed", fingerprint(LOCK), flush=True)
    for worker in starts():
        session.python(f"worker-{worker['id']}-{worker['arm']}", PACKAGE + ".render", worker["id"])
        if (worker["id"] + 1) % 6 == 0:
            print("V8 starts", worker["id"] + 1, flush=True)
    session.python("score", PACKAGE + ".score")
    if seal() != locked:
        raise RuntimeError("V8 sources changed during measurement")
