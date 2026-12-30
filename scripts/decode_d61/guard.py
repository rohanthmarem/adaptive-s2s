from __future__ import annotations

import os
import signal
import sys
from pathlib import Path
from time import perf_counter_ns as now

from scripts.decode_d56.guard import admitted, stamp
from scripts.reasoning_audio_repair.common import check_id, checkpoint, encoded, require

from .contract import GUARD, INFERENCE, OUTPUT, PLAN, PROTOCOL_SHA, RESULT, ROOT, STAGES
from .contract import interruption, protocol, raw, read, registration, save


def validate(launch, proof, stage, plan, previous):
    cap, bound = protocol()["limits"][stage]
    keys = ("study", "mode", "pid", "plan", "previous", "grant_ns", "limit", "deadline", "initial", "swap_initial")
    require(launch["status"] == "admitted" and proof["status"] == "pass"
            and all(encoded(launch[k]) == encoded(proof[k]) for k in keys)
            and proof["study"] == "D61" and proof["mode"] == stage and proof["plan"] == plan
            and proof["previous"] == previous and (proof["limit"], proof["deadline"]) == (cap, bound)
            and proof["empty_group"] is True and type(proof["return_code"]) is int and proof["return_code"] == 0
            and "error" not in proof and "error" not in launch, "guard_identity")
    check_id(proof["receipt"])
    require(admitted(proof, True, cap, proof["initial"], proof["swap_initial"])
            and admitted(proof, True, cap, launch["after"], launch["swap_after"])
            and admitted(proof, False, cap, proof["after"], proof["swap_after"]), "guard_pressure")
    require(all(type(proof[k]) is int and proof[k] > 0 for k in ("pid", "grant_ns"))
            and type(proof["elapsed"]) in (int, float) and 0 < proof["elapsed"] <= bound
            and all(type(proof[k]) is int and proof[k] >= 0
                    for k in ("samples", "concurrent", "rss", "physical", "combined"))
            and max(proof["rss"], proof["physical"]) <= proof["combined"] <= cap * 2**20, "guard_usage")
    if stage in INFERENCE:
        require(proof["preflight_ns"] == launch["preflight_ns"] > 0, "preflight")
        require(min(proof[k] for k in ("samples", "concurrent", "combined", "rss", "physical")) > 0, "group_evidence")


def check_worker(stage, proof, payload):
    root = OUTPUT / stage
    record = read(root / "receipt.json")
    require(payload == encoded(record) + b"\n" and record["study"] == "D61" and record["phase"] == stage
            and record["status"] == "complete" and record["plan_sha256"] == proof["plan"]
            and record["protocol_sha256"] == PROTOCOL_SHA and record["admission"] == checkpoint(root / "admission.json")
            and "error" not in record and "failure_lines" not in record, "worker_identity")
    require(all(type(record[k]) is int and record[k] >= 0 for k in (
        "grant_to_worker_ns", "wall_ns", "process_cpu_ns", "children_cpu_ns", "peak_rss_bytes", "peak_child_rss_bytes"))
        and 0 < record["wall_ns"] <= round(proof["elapsed"] * 1e9)
        and type(record["peak_physical_bytes"]) is int and 0 < record["peak_physical_bytes"] <= proof["limit"] * 2**20
        and 0 < record["peak_rss_bytes"] + record["peak_child_rss_bytes"] <= proof["limit"] * 2**20,
        "worker_limits")
    if stage in INFERENCE:
        require(encoded(record["prior"]) == encoded(interruption()), "interruption")
    if stage == "extract":
        from .inputs import extraction

        extraction(record)
    if stage == "diagnostic":
        from .audit import review

        checked = review(record)
        require(encoded(checked["projection"]) == encoded(record["analysis"]), "analysis record")
    if stage == "synthetic":
        require(record["tests"] == record["planned"] == read(PLAN)["tests"]
                and not record["failed"] and record["inference"] is False, "synthetic_count")
    if stage in ("export", "verify"):
        require(record["result_sha256"] == checkpoint(RESULT) and record["authorized"] is False, "local result")
    return record


def read_stage(stage, plan, previous):
    root = OUTPUT / stage
    launch, proof = read(root / "admission.json"), read(root / "guard.json")
    validate(launch, proof, stage, plan, previous)
    require(proof["receipt"] == checkpoint(root / "receipt.json"), "receipt_digest")
    record = check_worker(stage, proof, raw(root / "receipt.json"))
    return record, proof


def preceding(stage, plan):
    if stage in INFERENCE:
        interruption()
    history = {}
    previous = None
    for name in STAGES[:STAGES.index(stage)]:
        history[name] = read_stage(name, plan, previous)
        previous = checkpoint(OUTPUT / name / "guard.json")
    return previous, history


def execute(stage):
    require(stage in STAGES and sys.platform == "darwin" and os.environ.get("MLX_ENABLE_TF32") == "0",
            "owner_environment")
    os.environ.update(CUDA_VISIBLE_DEVICES="", GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="file",
                      GIT_TERMINAL_PROMPT="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    plan = registration()
    previous, _ = preceding(stage, plan)
    root = OUTPUT / stage
    require(not root.exists() and root.resolve() == root and (stage == "verify" or not RESULT.exists()), "fresh_stage")
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / GUARD.parent)]
    import guard_spoken_reasoning as local
    import voice_lane30 as group

    require(Path(group.__file__).resolve() == ROOT / GUARD and group.LIMIT == 6144
            and str(group.SOURCE) == protocol()["extract"]["file"], "group_source")
    os.environ.update(local.environment())
    cap, deadline = protocol()["limits"][stage]
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    proof = dict(study="D61", mode=stage, pid=os.getpid(), plan=plan, previous=previous, limit=cap, deadline=deadline,
                 status="hold", at=stamp(), samples=0, concurrent=0, rss=0, physical=0, combined=0)

    def check(initial=False):
        proof.update(swap_after=group.sample(), after=group.resident())
        require(admitted(proof, initial, cap, proof["after"], proof["swap_after"]), "admission_floor")

    def stop(signum, frame):
        raise InterruptedError("guard_signal")

    signal.signal(signal.SIGTERM, stop)
    os.nice(12)
    try:
        proof.update(initial=group.resident(), swap_initial=group.sample())
        require(admitted(proof, True, cap, proof["initial"], proof["swap_initial"]), "initial_floor")
        if stage in INFERENCE:
            start = now()
            local.preflight()
            proof["preflight_ns"] = now() - start
        check(True)
        group.stable(6, lambda: check(True))
        check(True)
        proof.update(status="admitted", grant_ns=now(), granted=stamp())
        save(root / "admission.json", proof)
        proof["status"] = "stopped"
        os.environ["D61_PARENT"] = str(os.getpid())
        command = [".venv/bin/python", "-B", "-u", "-m", "scripts.decode_d61.worker", stage]
        group.guard(command, proof, check, cap=cap, deadline=deadline)
        payload = raw(root / "receipt.json")
        record = check_worker(stage, proof, payload)
        proof.update(receipt=checkpoint(root / "receipt.json"))
        require(registration() == plan and preceding(stage, plan)[0] == previous, "changed_stage")
        check()
        validate(read(root / "admission.json"), proof | {"status": "pass"}, stage, plan, previous)
        proof["status"] = "pass"
    except BaseException as exc:
        proof["error"] = type(exc).__name__
    finally:
        proof["end"] = stamp()
        path = root / "guard.json"
        key = save(path, proof)
        print(stage, proof["status"], key, "peak MiB", round(proof["combined"] / 2**20, 2),
              "elapsed s", round(proof.get("elapsed", 0), 3), flush=True)
    if proof["status"] != "pass":
        raise SystemExit(2 if proof["status"] == "hold" else 1)
    if stage == "synthetic":
        print("synthetic tests", record["tests"])
    elif stage == "extract":
        print("matched prompt", record["extraction"]["prompt_sha256"])
    elif stage == "diagnostic":
        forecast = record["analysis"]
        print("projection", forecast["decision"], "failed", forecast["warm"]["tiles"]["clip"]["failed"])
    else:
        print("local analysis", record["result_sha256"], "decision", record["decision"])
