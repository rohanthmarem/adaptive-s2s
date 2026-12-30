from __future__ import annotations

import math
import os
import signal
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns as now

from scripts.reasoning_audio_repair.common import check_id, checkpoint, encoded, require

from .contract import GUARD, NATIVE, OUTPUT, PLAN, PROTOCOL_SHA, RESULT, ROOT, STAGES, committed
from .contract import protocol, raw, read, registration, save


def admitted(record, initial, cap, current, swap):
    ram, backing = (cap + 3250, cap + 250) if initial else (3750, 2580)
    return (len(swap) == 3 and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in swap)
            and swap[0] <= record["swap_initial"][0] and swap[1] >= 810 and swap[2] == 1
            and all(type(current[k]) is int for k in ("ram", "diskpages", "out"))
            and current["ram"] >= ram and current["diskpages"] >= backing
            and current["out"] == record["initial"]["out"] >= 0)


def validate(launch, proof, stage, plan, previous):
    cap, bound = protocol()["limits"][stage]
    keys = ("study", "mode", "pid", "plan", "previous", "grant_ns", "limit", "deadline", "initial", "swap_initial")
    require(launch["status"] == "admitted" and proof["status"] == "pass"
            and all(encoded(launch[k]) == encoded(proof[k]) for k in keys)
            and proof["study"] == "D56" and proof["mode"] == stage and proof["plan"] == plan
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
    if stage in ("build", "fixture", "pace"):
        require(min(proof[k] for k in ("samples", "concurrent", "combined", "rss", "physical")) > 0, "group_evidence")


def check_worker(stage, proof, payload):
    root = OUTPUT / stage
    record = read(root / "receipt.json")
    require(payload == encoded(record) + b"\n" and record["study"] == "D56" and record["phase"] == stage
            and record["status"] == "matched" and record["plan_sha256"] == proof["plan"]
            and record["protocol_sha256"] == PROTOCOL_SHA and record["admission"] == checkpoint(root / "admission.json")
            and "error" not in record and "failure_lines" not in record, "worker_identity")
    require(all(type(record[k]) is int and record[k] >= 0 for k in (
        "grant_to_worker_ns", "wall_ns", "process_cpu_ns", "children_cpu_ns", "peak_rss_bytes", "peak_child_rss_bytes"))
        and 0 < record["wall_ns"] <= round(proof["elapsed"] * 1e9)
        and 0 < record["peak_rss_bytes"] + record["peak_child_rss_bytes"] <= proof["limit"] * 2**20,
        "worker_limits")
    return record


def read_stage(stage, plan, previous):
    root = OUTPUT / stage
    launch, proof = read(root / "admission.json"), read(root / "guard.json")
    validate(launch, proof, stage, plan, previous)
    require(proof["receipt"] == checkpoint(root / "receipt.json"), "receipt_digest")
    record = check_worker(stage, proof, raw(root / "receipt.json"))
    if stage == "synthetic":
        require(record["tests"] == read(PLAN)["tests"] and record["inference"] is False, "synthetic_count")
    return record, proof


def preceding(stage, plan):
    history = {}
    previous = None
    for name in STAGES[:STAGES.index(stage)]:
        history[name] = read_stage(name, plan, previous)
        previous = checkpoint(OUTPUT / name / "guard.json")
    if stage in ("pace", "export", "verify"):
        require(committed(NATIVE) == encoded(native_receipt(history)) + b"\n", "native_commit")
    if stage == "verify":
        require(history["export"][0]["result_sha256"] == checkpoint(RESULT), "export_changed")
    return previous, history


def native_receipt(history):
    build, fixture = (history[name][0] for name in ("build", "fixture"))
    require(build["compiler_calls"] == 1 and build["dylib_sha256"] == fixture["dylib_sha256"]
            and build["control_sha256"] == fixture["control_sha256"] and fixture["matched_outputs"] == 120
            and fixture["seed"] == 49001 and len(fixture["cases"]) == 20, "native_coverage")
    fields = ("wall_ns", "process_cpu_ns", "children_cpu_ns", "peak_rss_bytes", "peak_child_rss_bytes")
    costs = {name: {k: history[name][0][k] for k in fields} for name in ("build", "fixture")}
    return dict(study="D56", plan_sha256=build["plan_sha256"], protocol_sha256=PROTOCOL_SHA,
                dylib_sha256=build["dylib_sha256"], control_sha256=build["control_sha256"], costs=costs,
                receipt_sha256={k: history[k][1]["receipt"] for k in STAGES[:3]},
                guard_sha256={k: checkpoint(OUTPUT / k / "guard.json") for k in STAGES[:3]},
                cases=20, reference_outputs=40, matched_outputs=120, inference_on_user_data=False)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def execute(stage):
    require(stage in STAGES and sys.platform == "darwin" and os.environ.get("MLX_ENABLE_TF32") == "0",
            "owner_environment")
    os.environ.update(CUDA_VISIBLE_DEVICES="", GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="file",
                      GIT_TERMINAL_PROMPT="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    plan = registration()
    previous, history = preceding(stage, plan)
    root = OUTPUT / stage
    require(not root.exists() and root.resolve() == root and (stage == "verify" or not RESULT.exists())
            and (stage not in STAGES[:3] or not NATIVE.exists()), "fresh_stage")
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / GUARD.parent)]
    import guard_spoken_reasoning as local
    import voice_lane30 as group

    require(Path(group.__file__).resolve() == ROOT / GUARD and group.LIMIT == 6144
            and str(group.SOURCE) == protocol()["input"]["file"], "group_source")
    cap, deadline = protocol()["limits"][stage]
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    proof = dict(study="D56", mode=stage, pid=os.getpid(), plan=plan, previous=previous, limit=cap, deadline=deadline,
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
        if stage == "fixture":
            start = now()
            local.preflight()
            proof["preflight_ns"] = now() - start
        check(True)
        group.stable(6, lambda: check(True))
        check(True)
        proof.update(status="admitted", grant_ns=now(), granted=stamp())
        save(root / "admission.json", proof)
        proof["status"] = "stopped"
        os.environ["D56_PARENT"] = str(os.getpid())
        command = [".venv/bin/python", "-B", "-u", "-m", "scripts.decode_d56.worker", stage]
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
        key = save(root / "guard.json", proof)
        print(stage, proof["status"], key, "peak MiB", round(proof["combined"] / 2**20, 2),
              "elapsed s", round(proof.get("elapsed", 0), 3), flush=True)
    if proof["status"] != "pass":
        raise SystemExit(2 if proof["status"] == "hold" else 1)
    history[stage] = read_stage(stage, plan, previous)
    if stage == "synthetic":
        print("synthetic tests", record["tests"])
    elif stage == "fixture":
        print("native", save(NATIVE, native_receipt(history)), "matches", record["matched_outputs"])
    elif stage in ("export", "verify"):
        print("result", record["result_sha256"], "decision", record["decision"])
