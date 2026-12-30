from __future__ import annotations

import math
import os
import resource
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns as now

from scripts.reasoning_audio_repair.common import (
    Rejected,
    check_id,
    checkpoint,
    encoded,
    require,
)

from .contract import (
    GUARD,
    OUTPUT,
    RESULT,
    ROOT,
    STAGES,
    protocol,
    protocol_sha256,
    raw,
    read,
    registration,
    save,
)

METAL = ("run",)


def stamp():
    return datetime.now(UTC).isoformat()


def admitted(record, initial, cap, current, swap):
    ram, backing = (cap + 3250, cap + 250) if initial else (3750, 2580)
    return (
        len(swap) == 3
        and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in swap)
        and swap[0] <= record["swap_initial"][0]
        and swap[1] >= 810
        and swap[2] == 1
        and all(type(current[k]) is int for k in ("ram", "diskpages", "out"))
        and current["ram"] >= ram
        and current["diskpages"] >= backing
        and current["out"] == record["initial"]["out"] >= 0
    )


def validate(launch, proof, stage, plan, previous):
    cap, bound = protocol()["limits"][stage]
    keys = ("study", "mode", "pid", "plan", "previous", "grant_ns", "limit", "deadline", "initial", "swap_initial")
    require(
        launch["status"] == "admitted"
        and proof["status"] == "pass"
        and all(encoded(launch[k]) == encoded(proof[k]) for k in keys)
        and proof["study"] == "D63"
        and proof["mode"] == stage
        and proof["plan"] == plan
        and proof["previous"] == previous
        and (proof["limit"], proof["deadline"]) == (cap, bound)
        and proof["empty_group"] is True
        and type(proof["return_code"]) is int
        and proof["return_code"] == 0
        and "error" not in proof
        and "error" not in launch,
        "guard_identity",
    )
    check_id(proof["receipt"])
    require(
        admitted(proof, True, cap, proof["initial"], proof["swap_initial"])
        and admitted(proof, True, cap, launch["after"], launch["swap_after"])
        and admitted(proof, False, cap, proof["after"], proof["swap_after"]),
        "guard_pressure",
    )
    require(
        all(type(proof[k]) is int and proof[k] > 0 for k in ("pid", "grant_ns"))
        and type(proof["elapsed"]) in (int, float)
        and 0 < proof["elapsed"] <= bound
        and all(type(proof[k]) is int and proof[k] >= 0 for k in ("samples", "concurrent", "rss", "physical", "combined"))
        and max(proof["rss"], proof["physical"]) <= proof["combined"] <= cap * 2**20,
        "guard_usage",
    )
    if stage in METAL:
        require(proof["preflight_ns"] == launch["preflight_ns"] > 0, "preflight")
        require(min(proof[k] for k in ("samples", "concurrent", "combined", "rss", "physical")) > 0, "group_evidence")


def check_worker(stage, proof, payload, *, output_root=None):
    base = OUTPUT if output_root is None else Path(output_root)
    root = base / stage
    record = read(root / "receipt.json")
    require(
        payload == encoded(record) + b"\n"
        and record["study"] == "D63"
        and record["phase"] == stage
        and record["status"] == "complete"
        and record["plan_sha256"] == proof["plan"]
        and record["protocol_sha256"] == protocol_sha256()
        and record["admission"] == checkpoint(root / "admission.json")
        and "error" not in record
        and "failure_lines" not in record,
        "worker_identity",
    )
    require(
        all(
            type(record[k]) is int and record[k] >= 0
            for k in (
                "grant_to_worker_ns",
                "wall_ns",
                "process_cpu_ns",
                "children_cpu_ns",
                "peak_rss_bytes",
                "peak_child_rss_bytes",
            )
        )
        and 0 < record["wall_ns"] <= round(proof["elapsed"] * 1e9) + 5_000_000
        and 0 < record["peak_rss_bytes"] + record["peak_child_rss_bytes"] <= proof["limit"] * 2**20,
        "worker_limits",
    )
    if "peak_physical_bytes" in record:
        require(
            type(record["peak_physical_bytes"]) is int
            and 0 < record["peak_physical_bytes"] <= proof["limit"] * 2**20,
            "worker_physical",
        )
    if stage == "synthetic":
        require(
            record["inference"] is False
            and not record["failed"]
            and record["asr_capacity_frozen"] == 4
            and record["asr_capacity_target"] == 8,
            "synthetic_check",
        )
    if stage in ("score", "verify"):
        require(record["result_sha256"] == checkpoint(ROOT / RESULT), "result_digest")
    return record


def read_stage(stage, plan, previous, *, output_root=None):
    base = OUTPUT if output_root is None else Path(output_root)
    root = base / stage
    launch, proof = read(root / "admission.json"), read(root / "guard.json")
    validate(launch, proof, stage, plan, previous)
    require(proof["receipt"] == checkpoint(root / "receipt.json"), "receipt_digest")
    record = check_worker(stage, proof, raw(root / "receipt.json"), output_root=base)
    return record, proof


def preceding(stage, plan, *, output_root=None):
    base = OUTPUT if output_root is None else Path(output_root)
    history = {}
    previous = None
    for name in STAGES[: STAGES.index(stage)]:
        history[name] = read_stage(name, plan, previous, output_root=base)
        previous = checkpoint(base / name / "guard.json")
    if stage == "verify":
        require(history["score"][0]["result_sha256"] == checkpoint(ROOT / RESULT), "score_changed")
    return previous, history


def _portable_snapshot(cap):
    return {"ram": cap + 4096, "diskpages": cap + 4096, "out": 0}, [0.0, 4096.0, 1]


def _portable_guard(command, proof, cap, deadline, env):
    started = time.monotonic()
    proc = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    samples = 0
    try:
        while proc.poll() is None:
            samples += 1
            if time.monotonic() - started > deadline:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
                raise TimeoutError("deadline_exceeded")
            try:
                proc.wait(timeout=0.05)
            except subprocess.TimeoutExpired:
                continue
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)
    elapsed = max(time.monotonic() - started, 1e-6)
    usage = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    rss_bytes = usage if sys.platform == "darwin" else usage * 1024
    proof.update(
        elapsed=elapsed,
        return_code=proc.returncode,
        empty_group=True,
        samples=max(1, samples),
        concurrent=1,
        rss=rss_bytes,
        physical=rss_bytes,
        combined=rss_bytes,
    )
    require(proc.returncode == 0 and rss_bytes <= cap * 2**20, "portable_guard_failed")


def _offline_env():
    env = dict(os.environ)
    env.update(
        CUDA_VISIBLE_DEVICES="",
        GIT_NO_LAZY_FETCH="1",
        GIT_ALLOW_PROTOCOL="file",
        GIT_TERMINAL_PROMPT="0",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        ONNX_PROVIDER="CPUExecutionProvider",
        OMP_NUM_THREADS="1",
        OMP_THREAD_LIMIT="1",
        VECLIB_MAXIMUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        BLIS_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
    )
    return env


def execute(stage, *, output_root=None, portable=False):
    require(stage in STAGES and os.environ.get("MLX_ENABLE_TF32") == "0", "owner_environment")
    use_darwin_guard = sys.platform == "darwin" and not portable
    if stage in METAL:
        require(sys.platform == "darwin" and use_darwin_guard, "darwin_required_for_run")
    env = _offline_env()
    os.environ.update(env)
    plan = registration()
    base = OUTPUT if output_root is None else Path(output_root).resolve()
    previous, _ = preceding(stage, plan, output_root=base)
    root = base / stage
    require(
        not root.exists() and (stage == "verify" or not (ROOT / RESULT).exists() or output_root is not None),
        "fresh_stage",
    )
    cap, deadline = protocol()["limits"][stage]
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    proof = {
        "study": "D63",
        "mode": stage,
        "pid": os.getpid(),
        "plan": plan,
        "previous": previous,
        "limit": cap,
        "deadline": deadline,
        "status": "hold",
        "at": stamp(),
        "samples": 0,
        "concurrent": 0,
        "rss": 0,
        "physical": 0,
        "combined": 0,
    }

    if use_darwin_guard:
        sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / GUARD.parent)]
        import guard_spoken_reasoning as local
        import voice_lane30 as group

        require(
            Path(group.__file__).resolve() == ROOT / GUARD
            and group.LIMIT == 6144
            and str(group.SOURCE) == protocol()["input"]["file"],
            "group_source",
        )
        os.environ.update(local.environment())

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
            if stage in METAL:
                start = now()
                local.preflight()
                proof["preflight_ns"] = now() - start
            check(True)
            group.stable(6, lambda: check(True))
            check(True)
            proof.update(status="admitted", grant_ns=now(), granted=stamp())
            save(root / "admission.json", proof)
            proof["status"] = "stopped"
            os.environ["D63_PARENT"] = str(os.getpid())
            os.environ["D63_OUTPUT"] = str(base)
            command = [sys.executable, "-B", "-u", "-m", "scripts.decode_d63.runner", stage]
            group.guard(command, proof, check, cap=cap, deadline=deadline)
            payload = raw(root / "receipt.json")
            record = check_worker(stage, proof, payload, output_root=base)
            proof.update(receipt=checkpoint(root / "receipt.json"))
            require(registration() == plan and preceding(stage, plan, output_root=base)[0] == previous, "changed_stage")
            check()
            validate(read(root / "admission.json"), proof | {"status": "pass"}, stage, plan, previous)
            proof["status"] = "pass"
        except (
            Rejected,
            OSError,
            ValueError,
            RuntimeError,
            LookupError,
            TypeError,
            AssertionError,
            ArithmeticError,
            KeyboardInterrupt,
            SystemExit,
        ) as exc:
            proof["error"] = type(exc).__name__
        finally:
            proof["end"] = stamp()
            key = save(root / "guard.json", proof)
            print(
                stage,
                proof["status"],
                key,
                "peak MiB",
                round(proof["combined"] / 2**20, 2),
                "elapsed s",
                round(proof.get("elapsed", 0), 3),
                flush=True,
            )
    else:
        try:
            res, sw = _portable_snapshot(cap)
            proof.update(initial=res, swap_initial=sw, after=res, swap_after=sw)
            require(admitted(proof, True, cap, proof["initial"], proof["swap_initial"]), "initial_floor")
            proof.update(status="admitted", grant_ns=now(), granted=stamp())
            save(root / "admission.json", proof)
            proof["status"] = "stopped"
            child_env = env | {
                "D63_PARENT": str(os.getpid()),
                "D63_OUTPUT": str(base),
                "D63_PORTABLE": "1",
                "PYTHONPATH": f"{ROOT}:{ROOT / 'src'}:{ROOT / 'scripts'}",
            }
            command = [sys.executable, "-B", "-u", "-m", "scripts.decode_d63.runner", stage]
            _portable_guard(command, proof, cap, deadline, child_env)
            payload = raw(root / "receipt.json")
            record = check_worker(stage, proof, payload, output_root=base)
            proof.update(receipt=checkpoint(root / "receipt.json"))
            res_after, sw_after = _portable_snapshot(cap)
            proof.update(after=res_after, swap_after=sw_after)
            validate(read(root / "admission.json"), proof | {"status": "pass"}, stage, plan, previous)
            proof["status"] = "pass"
        except (
            Rejected,
            OSError,
            ValueError,
            RuntimeError,
            LookupError,
            TypeError,
            AssertionError,
            ArithmeticError,
            KeyboardInterrupt,
            SystemExit,
        ) as exc:
            proof["error"] = type(exc).__name__
        finally:
            proof["end"] = stamp()
            key = save(root / "guard.json", proof)
            print(
                stage,
                proof["status"],
                key,
                "peak MiB",
                round(proof["combined"] / 2**20, 2),
                "elapsed s",
                round(proof.get("elapsed", 0), 3),
                flush=True,
            )

    if proof["status"] != "pass":
        raise SystemExit(2 if proof["status"] == "hold" else 1)
    read_stage(stage, plan, previous, output_root=base)
    if stage == "synthetic":
        print("synthetic tests", record["tests"], flush=True)
    elif stage == "run":
        print("run decision", record["summary"]["decision"], "passed", record["summary"]["passed"], flush=True)
    else:
        print("result", record["result_sha256"], "decision", record["decision"], flush=True)
    return record
