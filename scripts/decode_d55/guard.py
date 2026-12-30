from __future__ import annotations

import os
import signal
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns as now

from . import OUTPUT, PLAN, ROOT, STAGES, digest, pin, protocol, read, registration, require, save
from .inventory import validate_assignment


def bounds(stage):
    require(stage in STAGES, "stage")
    return protocol()["limits"]["block" if stage.startswith("block") else stage]


def admitted(initial, swap, current, reading, settings, cap, admission):
    ram = cap + settings["ram_admission_over_cap_mib"] if admission else settings["active_ram_mib"]
    backing = cap + settings["file_admission_over_cap_mib"] if admission else settings["active_file_mib"]
    return (current["ram"] >= ram and current["diskpages"] >= backing and current["out"] == initial["out"]
            and reading[0] <= swap[0] and reading[1] >= settings["swap_free_min_mib"]
            and reading[2] == settings["pressure"])


def stamp():
    return datetime.now(timezone.utc).isoformat()


def read_stage(stage, previous, assignment):
    root = OUTPUT / stage
    require(root.resolve() == ROOT / root, "receipt root")
    launch, guard = read(root / "admission.json"), read(root / "guard.json")
    cap = bounds(stage)
    settings = protocol()["limits"]
    plan = digest(PLAN)
    require(guard["stage"] == stage and guard["plan"] == plan and guard["previous"] == previous
            and guard["assignment"] == assignment and guard["limits"] == cap
            and guard["status"] == "pass" and guard["empty_group"] and guard["return_code"] == 0
            and 0 < guard["elapsed"] <= cap["seconds"] and 0 <= guard["combined"] <= cap["mib"] * 2**20,
            "guard receipt")
    require(all(launch[k] == guard[k] for k in ("stage", "plan", "previous", "assignment", "limits",
                                               "initial", "swap_initial", "granted", "grant_ns", "pid")),
            "guard identity")
    if stage.startswith("block"):
        require(guard["samples"] > 0 and guard["concurrent"] > 0 and guard["combined"] > 0, "group evidence")
    for record, admission in ((launch, True), (guard, False)):
        require(admitted(guard["initial"], guard["swap_initial"], record["after"], record["swap_after"],
                         settings, cap["mib"], admission), "resource evidence")
    path = root / "receipt.json"
    require(guard["receipt"] == digest(path), "receipt seal")
    record = read(path)
    require(record["stage"] == stage and record["plan"] == plan and record["status"] == "complete" and
            record["admission"] == digest(root / "admission.json") and
            0 < record["peak_self"] + record["peak_child"] <= cap["mib"] * 2**20, "worker evidence")
    return record, guard


def preceding(stage, assignment):
    previous = rows = None
    for prior in STAGES[:STAGES.index(stage)]:
        record, _ = read_stage(prior, previous, assignment if rows is not None else None)
        previous = digest(OUTPUT / prior / "guard.json")
        if prior == "inventory":
            data = record["data"]
            rows = data["rows"]
            validate_assignment(rows)
            require(assignment == data["assignment"] == pin(rows), "assignment mismatch")
    require((rows is None) == (assignment is None), "assignment switch")
    return previous, rows


def execute(stage, assignment):
    plan = registration()
    previous, _ = preceding(stage, assignment)
    root = OUTPUT / stage
    require(sys.platform == "darwin" and not root.exists() and root.absolute() == root.resolve(), "fresh stage")
    sys.path[:0] = ["scripts", "out/encoder_v6"]
    import guard_spoken_reasoning as local
    import voice_lane30 as group

    require(Path(group.__file__).resolve() == ROOT / "out/encoder_v6/voice_lane30.py"
            and group.LIMIT == 6144, "D48 guard")
    settings = protocol()["limits"]
    limits = bounds(stage)
    cap = limits["mib"]
    OUTPUT.mkdir(parents=True, exist_ok=True, mode=0o700)
    record = dict(stage=stage, plan=plan, previous=previous, assignment=assignment, limits=limits, at=stamp(),
                  pid=os.getpid(), status="hold", samples=0, concurrent=0, rss=0, physical=0, combined=0)

    def check(admission=False):
        record.update(swap_after=group.sample(), after=group.resident())
        require(admitted(record["initial"], record["swap_initial"], record["after"], record["swap_after"],
                         settings, cap, admission), "guard floor")

    def stop(signum, frame):
        raise InterruptedError("interrupted")

    signal.signal(signal.SIGTERM, stop)
    os.nice(12)
    try:
        record.update(initial=group.resident(), swap_initial=group.sample())
        require(admitted(record["initial"], record["swap_initial"], record["initial"], record["swap_initial"],
                         settings, cap, True), "initial floor")
        if stage.startswith("block"):
            start = now()
            local.preflight()
            record["preflight_ns"] = now() - start
        check(True)
        group.stable(settings["stable_seconds"], lambda: check(True))
        check(True)
        root.mkdir(mode=0o700)
        record.update(status="stopped", granted=stamp(), grant_ns=now())
        save(root / "admission.json", record)
        os.environ.update(D55_PARENT=str(os.getpid()), CUDA_VISIBLE_DEVICES="", GIT_NO_LAZY_FETCH="1",
                          GIT_ALLOW_PROTOCOL="file", GIT_TERMINAL_PROMPT="0", HF_HUB_OFFLINE="1",
                          TRANSFORMERS_OFFLINE="1", MLX_ENABLE_TF32="0")
        command = [".venv/bin/python", "-B", "-u", "-m", "scripts.decode_d55.worker", stage]
        group.guard(command, record, check, cap=cap, deadline=limits["seconds"])
        require(record["elapsed"] <= limits["seconds"] and record["empty_group"], "deadline or group")
        receipt = read(root / "receipt.json")
        require(receipt["status"] == "complete" and receipt["plan"] == plan, "worker failed")
        record.update(receipt=digest(root / "receipt.json"), status="pass")
    except BaseException as failure:
        record["error"] = type(failure).__name__
    finally:
        record.update(end=stamp())
        path = root / "guard.json" if record["status"] != "hold" else OUTPUT / f"hold-{stage}-{os.getpid()}.json"
        save(path, record)
        print(stage, record["status"], path, round(record["combined"] / 2**20, 2), "MiB",
              round(record.get("elapsed", 0), 3), "s", flush=True)
    if record["status"] != "pass":
        raise SystemExit(2 if record["status"] == "hold" else 1)
    data = read_stage(stage, previous, assignment)[0]["data"]
    if stage == "inventory":
        print("assignment", data["assignment"], flush=True)
    if stage == "synthetic":
        print("tests", data["tests"], flush=True)
    if stage == "verify":
        print("review", data["decision"]["review"], "receipt", record["receipt"], flush=True)
