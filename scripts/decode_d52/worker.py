from __future__ import annotations

import ctypes
import gc
import importlib.util
import os
import resource
import subprocess
import sys
import unittest
from time import perf_counter_ns as now, process_time_ns as cpu

from scripts.decode_d51 import WHEEL, digest, encode, read, require, save

from . import API, OUTPUT, PLAN, registration, result, select_mode
from .guard import STEPS, limits_for

ASR = OUTPUT / "asr"


def synthetic():
    from . import SOURCE

    for path in SOURCE.glob("*.py"):
        compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
    spec = importlib.util.spec_from_file_location("test_decode_d52", "tests/test_decode_d52.py")
    checks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checks)
    suite = unittest.defaultTestLoader.loadTestsFromModule(checks)
    count = suite.countTestCases()
    run = unittest.TextTestRunner(verbosity=2).run(suite)
    require(run.wasSuccessful() and run.testsRun == count == read(PLAN)["tests"] and not run.skipped,
            "incomplete D52 tests")
    return {"tests": count, "inference": False}


def environment(arm, env):
    require(not {"MOONSHINE_ORT_SINGLE_THREAD", "D52_FRONTEND", "D52_RUNNER"}.intersection(env),
            "conflicting frontend options")
    _, option, _ = select_mode(arm)
    child = env | {"D52_RUNNER": str(os.getpid())}
    if option is not None:
        child["D52_FRONTEND"] = option
    return child


def select(arm):
    import decode_live_asr_assets as pins
    from scripts.decode_d51.observe import MODEL

    require("moonshine_voice" not in sys.modules and "MOONSHINE_ORT_SINGLE_THREAD" not in os.environ,
            "fresh stock process")
    require(os.environ.get("D52_FRONTEND") == select_mode(arm)[1], "frontend option")
    pins.API = (WHEEL if arm == "wheel" else API).resolve(strict=True)
    pins.MODEL = MODEL.resolve(strict=True)
    sys.path.insert(0, str(pins.API))
    return pins.API


def take(lib, arm):
    expected = select_mode(arm)[2]
    require(hasattr(lib, "d52_take") == (expected != 0), "frontend binary")
    if expected:
        readback = lib.d52_take
        readback.argtypes, readback.restype = (), ctypes.c_int
        require(readback() == expected and readback() == 0, "frontend options or stale observation")
    return expected


def child(index, plan):
    from guard_spoken_reasoning import THREAD_LIMITS

    require(os.getpgrp() == os.getppid() == int(os.environ["D52_RUNNER"]) and
            all(os.environ.get(name) == "1" for name in THREAD_LIMITS) and
            os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("ONNX_PROVIDER") == "CPUExecutionProvider" and
            os.environ.get("CUDA_VISIBLE_DEVICES") == "", "unprotected child")
    q = plan["qualification"]
    require(0 <= index < len(q["workers"]) and read(ASR / "admission.json")["plan"] == digest(PLAN)
            and not (ASR / "guard.json").exists(), "invalid worker")
    directory = ASR / f"w{index}"
    directory.mkdir(mode=0o700)
    arm, *ids = q["workers"][index]
    info = dict(index=index, arm=arm, status="failed", plan=digest(PLAN), hashes=[])
    start, before = now(), cpu()
    try:
        from scripts.decode_d51 import observe
        import torch

        torch.set_num_threads(1)
        api = select(arm)
        mode, _, _ = select_mode(arm)
        info.update(threads=torch.get_num_threads(), import_ns=now() - start)
        for subject in ids:
            trace = {"variant": arm}
            try:
                observe.capture(mode, q["ordered"][subject], plan, trace)
                from moonshine_voice.moonshine_api import _MoonshineLib

                trace["frontend"] = take(_MoonshineLib().lib, arm)
            finally:
                info["hashes"].append(save(directory / f"{subject}.json", trace))
            gc.collect()
        info.update(binary=observe.loaded(api, plan, mode), status="complete")
    except BaseException as error:
        info["error"] = type(error).__name__
        raise
    finally:
        info.update(wall_ns=now() - start, cpu_ns=cpu() - before, peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        save(directory / "worker.json", info)


def collected(plan):
    records = []
    for idx, (_, *ids) in enumerate(plan["qualification"]["workers"]):
        folder = ASR / f"w{idx}"
        data = read(folder / "worker.json")
        paths = [folder / f"{i}.json" for i in ids]
        require(data["plan"] == digest(PLAN) and [digest(p) for p in paths] == data["hashes"], "receipt mismatch")
        records.append(data | {"runs": [read(p) for p in paths]})
    return records


def evaluate(plan, build):
    from .score import summary

    report = summary(plan, collected(plan), build)
    print("ASR screen", report["qualified"], {a: v["gates"] for a, v in report["pairs"].items()}, flush=True)
    return report


def qualification(plan, build):
    from scripts.decode_d51.observe import assets

    start = now()
    assets(plan)
    preflight = now() - start
    wall = []
    for index, (arm, *_) in enumerate(plan["qualification"]["workers"]):
        begin = now()
        subprocess.run([sys.executable, "-B", "-u", "-m", "scripts.decode_d52.worker", "pair", str(index)],
                       stdin=subprocess.DEVNULL, check=True, env=environment(arm, os.environ))
        wall.append(now() - begin)
        print("completed pair", index, round(wall[-1] / 1e9, 3), flush=True)
    return {"assets_ns": preflight, "subprocess_ns": wall, "screen": evaluate(plan, build)}


def action(stage, plan):
    from .build import build, verify_build

    if stage == "synthetic":
        return synthetic()
    if stage == "build":
        return build(plan)
    binary = verify_build(plan)
    if stage == "verify-build":
        return binary
    require(binary == result("verify-build"), "stale verification")
    if stage == "asr":
        return qualification(plan, binary)
    original = result("asr")
    screen = evaluate(plan, binary)
    require(encode(original["screen"]) == encode(screen), "changed aggregate")
    return {"asr_sha256": digest(ASR / "receipt.json"), "qualified": screen["qualified"],
            "recomputed_from_packet_receipts": True, "inference": False}


def main(args):
    plan = registration()
    if len(args) == 2 and args[0] == "pair":
        child(int(args[1]), plan)
        return
    stage, = args
    directory = OUTPUT / stage
    require(stage in STEPS and os.getpgrp() == os.getpid() and int(os.environ["D52_PARENT"]) == os.getppid()
            and not (directory / "guard.json").exists() and read(directory / "admission.json")["plan"] == digest(PLAN),
            "protected group required")
    if stage != "synthetic":
        result(STEPS[STEPS.index(stage) - 1])
    record = dict(stage=stage, plan=digest(PLAN), status="stopped")
    start, before = now(), cpu()
    try:
        record["data"] = action(stage, plan)
        require(registration() == plan, "changed registration")
        record["peak_self"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        record["peak_child"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        require(record["peak_self"] + record["peak_child"] <= limits_for(stage, plan)["mib"] * 2**20,
                "observed high water")
        record["status"] = "complete"
    except BaseException as error:
        record["error"] = type(error).__name__
        raise
    finally:
        record.update(wall_ns=now() - start, cpu_ns=cpu() - before)
        save(directory / "receipt.json", record)


if __name__ == "__main__":
    main(sys.argv[1:])
