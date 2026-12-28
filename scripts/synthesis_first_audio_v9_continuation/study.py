from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from scripts.synthesis_first_audio_v9 import study as original
from scripts.synthesis_first_audio_v9.study import (
    PLAN, ROOT, encode, fingerprint, git_blob, prior, starts, turns, utc, write,
)

HERE = ROOT / "experiments/synthesis/first_audio_v9_continuation"
OUTPUT = ROOT / "out/synthesis/first_audio_v9_continuation"
PACKAGE = "scripts.synthesis_first_audio_v9_continuation"
SPEC = HERE / "spec.json"
REGISTRATION = HERE / "registration.json"
CONFIG = json.loads(SPEC.read_bytes())
DESIGN = CONFIG["design"]
ROWS = HERE / "records.jsonl"
WORKERS = HERE / "workers.jsonl"
LOCK = HERE / "lock.json"
RESULT = HERE / "result.json"
ORIGINAL = HERE.parent / "first_audio_v9"


def window(stage):
    grant = CONFIG["window"]
    start, end = (datetime.fromisoformat(grant[k]) for k in ("start", "end"))
    if (stage != "measure" or stage != grant["stage"] or grant["cap_mib"] != PLAN["limits"]["max_mib"][stage]
            or start.tzinfo != timezone.utc or end.tzinfo != timezone.utc
            or not 0 < (end - start).total_seconds() <= PLAN["limits"]["max_seconds"][stage]
            or git_blob(REGISTRATION) != os.environ.get("SYNTHESIS_V9_CONTINUATION_REGISTRATION")):
        raise ValueError("Invalid exploratory V9 reservation or registration")
    return start, end, grant["cap_mib"]


def cohort(name):
    first, last = DESIGN[name]["pairs_inclusive"]
    return [worker for worker in starts() if first <= worker["pair"] <= last]


def jobs(workers):
    return [job for worker in workers for job in turns(worker)]


def validate(observations, expected):
    if len(observations) != len(expected) or any(
        any(actual.get(k) != v for k, v in item.items()) for actual, item in zip(observations, expected, strict=True)
    ):
        raise ValueError("Original V9 order, membership or settings changed")


def verify_original():
    if (any(git_blob(ROOT / path) != value for path, value in CONFIG["original_git_blobs"].items())
            or fingerprint(original.LOCK) != CONFIG["original_lock_sha256"]
            or json.loads(original.LOCK.read_bytes()) != original.seal()):
        raise ValueError("Frozen V9 evidence, source or input changed")
    failure = json.loads((ORIGINAL / "measure.json").read_bytes())
    commands = failure["commands"]
    prior_starts = list(starts())[:12]
    if (failure["failure"] != CONFIG["original"]["failure"]
            or [c["task"] for c in commands] != [f"worker-{w['id']}-{w['arm']}" for w in prior_starts]
            or [c["status"] for c in commands] != [0] * 11 + [-9]):
        raise ValueError("V9 stop or last attempted worker changed")
    previous = json.loads(original.GREEN.read_bytes())
    if (previous["failure"] is not None or previous["seal"] != json.loads(original.LOCK.read_bytes())
            or [(c["task"], c["status"]) for c in previous["commands"]] != [("green", 0), ("panel", 0)]):
        raise ValueError("V9 test or panel integrity receipt changed")


def seal():
    verify_original()
    directory = Path(__file__).resolve().parent
    paths = [SPEC, *sorted(directory.glob("*.py"))]
    blobs = {str(path.relative_to(ROOT)): git_blob(path) for path in paths}
    if blobs != json.loads(REGISTRATION.read_bytes())["git_blobs"]:
        raise ValueError("Continuation changed after registration")
    frozen = directory.parent / "synthesis_first_audio_v9"
    renderer = (frozen / "render.py").read_text().replace(
        "from .stream import ObservedLoop", "from scripts.synthesis_first_audio_v9.stream import ObservedLoop"
    )
    if ((directory / "guard.py").read_bytes() != (frozen / "guard.py").read_bytes()
            or (directory / "render.py").read_text() != renderer):
        raise ValueError("V9 guard or renderer changed")
    workers = cohort("continuation")
    schedule = jobs(workers)
    if ([w["id"] for w in workers] != list(range(12, 93)) or schedule != original.schedule()[48:]
            or len(schedule) != DESIGN["continuation"]["turns"]):
        raise ValueError("Only the 81 untouched starts are eligible")
    return dict(
        exploratory=True, original_pass=False, registration=fingerprint(REGISTRATION),
        original_stop=fingerprint(ORIGINAL / "measure.json"), original_lock=fingerprint(original.LOCK),
        original_rows=fingerprint(original.ROWS), original_workers=fingerprint(original.WORKERS),
        sources={name: fingerprint(ROOT / name) for name in blobs},
        schedule=hashlib.sha256(encode(schedule)).hexdigest(), workers=len(workers), rows=len(schedule),
    )


def require_slot():
    start, end, _ = window("measure")
    expected = os.environ.get("SYNTHESIS_V9_CONTINUATION_JOB")
    requested = sys.argv[1] if len(sys.argv) == 2 else "score" if len(sys.argv) == 1 else None
    permitted = {"score", *(str(w["id"]) for w in cohort("continuation"))}
    if (expected != requested or requested not in permitted or not start <= utc() < end
            or os.environ.get("SYNTHESIS_V9_PARENT") != str(os.getppid())
            or os.environ.get("SYNTHESIS_V9_STAGE") != "measure"
            or os.environ.get("SYNTHESIS_V9_LOCK") != fingerprint(LOCK)
            or json.loads(LOCK.read_bytes()) != seal()):
        raise RuntimeError("V9 continuation requires a protected, untouched job")


def measure(session, locked):
    if not json.loads((HERE / "accounts.json").read_bytes())["valid"]:
        raise ValueError("Missing account status")
    write(LOCK, locked)
    home = OUTPUT / "home"
    home.mkdir(parents=True, mode=0o700)
    session.env.update(HOME=str(home), HF_HOME=str(home / "hf"), SYNTHESIS_V9_LOCK=fingerprint(LOCK))
    print("V9 exploratory sealed", fingerprint(LOCK), flush=True)
    for worker in cohort("continuation"):
        index = worker["id"]
        session.env["SYNTHESIS_V9_CONTINUATION_JOB"] = str(index)
        session.python(f"worker-{index}-{worker['arm']}", PACKAGE + ".render", index)
        if (index + 1) % 6 == 0:
            print("V9 exploratory completed", index - 11, flush=True)
    session.env["SYNTHESIS_V9_CONTINUATION_JOB"] = "score"
    session.python("score", PACKAGE + ".score")
