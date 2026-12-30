from __future__ import annotations

import os
import signal
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import OUTPUT, PLAN, digest, registration, require, result, save

STEPS = ("synthetic", "build", "verify-build", "asr", "verify")


def pressure_ok(limits, cap, base, initial, now, current, admitting):
    ram = cap + limits["ram_admission_over_cap_mib"] if admitting else limits["active_ram_mib"]
    file = cap + limits["file_admission_over_cap_mib"] if admitting else limits["active_file_mib"]
    return (now["ram"] >= ram and now["diskpages"] >= file and now["out"] == base["out"]
            and current[0] <= initial[0] and current[1] >= limits["swap_free_min_mib"]
            and current[2] == limits["pressure"])


def stamp():
    return datetime.now(timezone.utc).isoformat()


def limits_for(stage, plan):
    return plan["limits"]["verify" if stage == "verify-build" else stage]


def launch(stage):
    plan = registration()
    index = STEPS.index(stage)
    if index:
        result(STEPS[index - 1])
    sys.path[:0] = ["scripts", "out/encoder_v6"]
    import guard_spoken_reasoning as local
    import voice_lane30 as guard

    limits = plan["limits"]
    bound = limits_for(stage, plan)
    cap = bound["mib"]
    root = OUTPUT / stage
    require(sys.platform == "darwin" and not root.exists() and root.absolute() == root.resolve(), "stage blocked")
    if stage == "asr":
        local.preflight()
    base, initial = guard.resident(), guard.sample()
    record = dict(stage=stage, status="hold", plan=digest(PLAN), at=stamp(), initial=base, swap_initial=initial,
                  limits=bound, samples=0, concurrent=0, rss=0, physical=0, combined=0)
    OUTPUT.mkdir(parents=True, exist_ok=True, mode=0o700)

    def check(admitting=False):
        current = guard.sample()
        now = guard.resident()
        record.update(after=now, swap_after=current)
        require(pressure_ok(limits, cap, base, initial, now, current, admitting), "guard floor")

    def stop(signum, frame):
        raise InterruptedError("guard signal")

    signal.signal(signal.SIGTERM, stop)
    os.nice(12)
    try:
        check(True)
        guard.stable(limits["stable_seconds"], lambda: check(True))
        root.mkdir(mode=0o700)
        record.update(status="stopped", granted=stamp())
        save(root / "admission.json", record)
        os.environ.update(D51_PARENT=str(os.getpid()), CUDA_VISIBLE_DEVICES="", GIT_NO_LAZY_FETCH="1",
                          GIT_ALLOW_PROTOCOL="file", GIT_TERMINAL_PROMPT="0", CMAKE_BUILD_PARALLEL_LEVEL="1")
        command = [str(Path(".venv/bin/python")), "-B", "-u", "-m", "scripts.decode_d51.worker", stage]
        guard.guard(command, record, check, cap=cap, deadline=bound["seconds"])
        require(record["elapsed"] <= bound["seconds"] and record["empty_group"], "deadline or group")
        record.update(status="pass", receipt=digest(root / "receipt.json"))
    except BaseException as error:
        record.update(reason=type(error).__name__ + " " + str(error)[:160])
    finally:
        record.update(end=stamp())
        path = root / "guard.json" if record["status"] != "hold" else OUTPUT / f"hold-{stage}-{os.getpid()}.json"
        save(path, record)
        print(stage, record["status"], path, record.get("reason", ""),
              round(record["combined"] / 2**20, 2), "MiB", round(record.get("elapsed", 0), 3), "s", flush=True)
    if record["status"] != "pass":
        raise SystemExit(2 if record["status"] == "hold" else 1)
    result(stage)
