from __future__ import annotations

import argparse
import os
import signal
import sys
from pathlib import Path
from time import perf_counter_ns

from scripts.decode_d56.guard import stamp
from scripts.reasoning_audio_repair.common import require

from .contract import GUARD, OUTPUT, PUBLIC, ROOT, STAGES, protocol, registration, save
from .guard import admitted, claim, envelope, packet, preceding, precondition, verify


def execute(stage):
    require(stage in STAGES and sys.platform == "darwin" and sys.dont_write_bytecode
            and os.environ.get("MLX_ENABLE_TF32") == "0", "owner_environment")
    os.environ.update(CUDA_VISIBLE_DEVICES="", GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="file",
                      GIT_TERMINAL_PROMPT="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    plan = registration()
    previous, history = preceding(stage, plan)
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / GUARD.parent)]
    import voice_lane30 as group

    require(Path(group.__file__).resolve() == ROOT / GUARD and group.LIMIT == 6144
            and str(group.SOURCE) == protocol()["input"]["file"], "group_source")
    cap, deadline = protocol()["limits"][stage]

    def stop(signum, frame):
        raise InterruptedError("guard_signal")

    def check(initial=False):
        proof.update(swap_after=group.sample(), after=group.resident())
        require(admitted(proof, initial, cap, proof["after"], proof["swap_after"]), "admission_floor")

    signal.signal(signal.SIGTERM, stop)
    os.nice(12)
    before = dict(initial=group.resident(), swap_initial=group.sample(), at=stamp())
    proof = dict(study="D59", mode=stage, pid=os.getpid(), plan=plan, previous=previous, limit=cap, deadline=deadline,
                 before=before, status="hold", at=stamp(), samples=0, concurrent=0, rss=0, physical=0, combined=0)
    root = claim(OUTPUT, PUBLIC, stage, history, before)
    try:
        proof.update(initial=group.resident(), swap_initial=group.sample())
        precondition(before, cap, proof["initial"], proof["swap_initial"])
        check(True)
        group.stable(6, lambda: check(True))
        check(True)
        proof.update(status="admitted", grant_ns=perf_counter_ns(), granted=stamp())
        admission = save(root / "admission.json", envelope(proof))
        proof["status"] = "stopped"
        os.environ["D59B_PARENT"] = str(os.getpid())
        command = [".venv/bin/python", "-B", "-u", "-m", "scripts.decode_d59b.worker", stage]
        group.guard(command, proof, check, cap=cap, deadline=deadline)
        record, receipt = packet(root / "receipt.json")
        proof.update(receipt=receipt)
        launch, digest = packet(root / "admission.json")
        require(digest == admission and registration() == plan and preceding(stage, plan)[0] == previous, "stage_drift")
        check()
        verify(stage, plan, previous, launch, proof | {"status": "pass"}, record, admission, receipt)
        proof["status"] = "pass"
    except BaseException as exc:
        proof.update(status="hold" if "grant_ns" not in proof else "stopped", error=type(exc).__name__)
    finally:
        proof["end"] = stamp()
        key = save(root / "guard.json", envelope(proof))
        print("D59B", stage, proof["status"], key, "peak MiB", round(proof["combined"] / 2**20, 2),
              "elapsed s", round(proof.get("elapsed", 0), 3), flush=True)
    if proof["status"] != "pass":
        raise SystemExit(2 if proof["status"] == "hold" else 1)
    require(packet(root / "guard.json")[1] == key, "guard_readback")
    print({k: record[k] for k in ("tests", "decision", "pace_allowed", "disposition", "result_sha256") if k in record})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=STAGES)
    execute(parser.parse_args().phase)
