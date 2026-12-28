from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from scripts.synthesis_first_audio_v8 import study as prior
from scripts.synthesis_first_audio_v8.study import ROOT, encode, fingerprint, utc, write

HERE = ROOT / "experiments/synthesis/first_audio_v9"
OUTPUT = ROOT / "out/synthesis/first_audio_v9"
SPEC = HERE / "spec.json"
PLAN = json.loads(SPEC.read_bytes())
ORDER = PLAN["schedule"]
PACKAGE = "scripts.synthesis_first_audio_v9"
REGISTRATION = HERE / "registration.json"
ROWS = HERE / "records.jsonl"
WORKERS = HERE / "workers.jsonl"
LOCK = HERE / "lock.json"
RESULT = HERE / "result.json"
GREEN = HERE / "green.json"


def git_blob(path):
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()


def window(stage):
    grant = json.loads((HERE / f"{stage}_window.json").read_bytes())
    start, end = (datetime.fromisoformat(grant[k]) for k in ("start", "end"))
    limits = PLAN["limits"]
    if (stage != grant["stage"] or start.tzinfo != timezone.utc or end.tzinfo != timezone.utc
            or not 0 < (end - start).total_seconds() <= limits["max_seconds"][stage]
            or not 0 < grant["cap_mib"] <= limits["max_mib"][stage]
            or grant["registration_blob"] != git_blob(REGISTRATION)
            or (stage == "measure" and grant["green_blob"] != git_blob(GREEN))):
        raise ValueError("Invalid V9 runtime window or changed registration")
    return start, end, grant["cap_mib"]


def starts():
    orders = ORDER["order"]
    for pair in range(ORDER["cases"]):
        for rank, arm in enumerate(orders[pair % len(orders)]):
            yield dict(id=3 * pair + rank, pair=pair, arm=arm)


def turns(worker):
    primary = list(prior.turns(worker))
    for row in primary:
        yield row | dict(mic_lead_ms=0)
    extra = ORDER["secondary"]
    leads = extra["mic_lead_ms"]
    yield primary[0] | dict(position=extra["position"], phase_ms=extra["phase_ms"],
                            mic_lead_ms=leads[worker["pair"] % len(leads)])


def schedule():
    return [job for worker in starts() for job in turns(worker)]


def validate_order(rows, workers):
    for observed, expected in ((rows, schedule()), (workers, list(starts()))):
        if len(observed) != len(expected) or any(
            any(item.get(k) != v for k, v in job.items()) for item, job in zip(observed, expected, strict=True)
        ):
            raise ValueError("Expected each V9 start and turn in its registered position")


def seal():
    reference = PLAN["reference"]
    if (any(git_blob(prior.HERE / name) != value for name, value in reference["git_blobs"].items())
            or any(fingerprint(prior.HERE / name) != value for name, value in reference["sha256"].items())
            or prior.seal() != json.loads(prior.LOCK.read_bytes())):
        raise ValueError("Changed V8 evidence, code, dependencies or development panel")
    files = [
        SPEC, ROOT / "tests/test_synthesis_first_audio_v9.py", ROOT / "src/inkling_duplex/synthesis_continuation.py",
        ROOT / "scripts/decode_wake_live.py", ROOT / "scripts/decode_wake_queue.py",
        *sorted(Path(__file__).resolve().parent.glob("*.py")),
    ]
    blobs = {str(p.relative_to(ROOT)): git_blob(p) for p in files}
    if blobs != json.loads(REGISTRATION.read_bytes())["git_blobs"]:
        raise ValueError("V9 changed after registration")
    jobs = schedule()
    if (len(jobs) != ORDER["total"] or len(list(starts())) != ORDER["workers"]
            or sum(j["position"] == 0 for j in jobs) != ORDER["primary_first"]
            or sum(j["position"] in (1, 2) for j in jobs) != ORDER["primary_steady"]):
        raise ValueError("V9 schedule incomplete")
    return dict(
        registration=fingerprint(REGISTRATION), prior=fingerprint(prior.LOCK),
        sources={name: fingerprint(ROOT / name) for name in blobs},
        schedule=hashlib.sha256(encode(jobs)).hexdigest(), rows=len(jobs),
    )


def require_slot(stage="measure"):
    start, end, _ = window(stage)
    if (not start <= utc() < end or os.environ.get("SYNTHESIS_V9_PARENT") != str(os.getppid())
            or os.environ.get("SYNTHESIS_V9_STAGE") != stage
            or (stage == "measure" and (os.environ.get("SYNTHESIS_V9_LOCK") != fingerprint(LOCK)
                                        or json.loads(LOCK.read_bytes()) != seal()))):
        raise RuntimeError("V9 requires an active registered guard")


def measure(session, locked):
    green = json.loads(GREEN.read_bytes())
    if (not json.loads((HERE / "accounts.json").read_bytes())["valid"] or green["failure"] is not None
            or [(c["task"], c["status"]) for c in green["commands"]] != [("green", 0), ("panel", 0)]
            or green["seal"] != locked):
        raise ValueError("V9 checks, account preflight or seal invalid")
    write(LOCK, locked)
    home = OUTPUT / "home"
    home.mkdir(parents=True, mode=0o700)
    session.env.update(HOME=str(home), HF_HOME=str(home / "hf"), SYNTHESIS_V9_LOCK=fingerprint(LOCK))
    print("V9 sealed", fingerprint(LOCK), flush=True)
    for worker in starts():
        session.python(f"worker-{worker['id']}-{worker['arm']}", PACKAGE + ".render", worker["id"])
        if (worker["id"] + 1) % 6 == 0:
            print("V9 starts", worker["id"] + 1, flush=True)
    session.python("score", PACKAGE + ".score")


if __name__ == "__main__":
    require_slot("green")
    from scripts.synthesis_first_audio_v8.traces import development

    panel = development()
    print("V9 development", len(panel), len({t.case["group"] for t in panel}), prior.REFERENCE["digest"], flush=True)
