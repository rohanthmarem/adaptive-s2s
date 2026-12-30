from __future__ import annotations

import ctypes
import gc
import importlib.util
import os
import resource
import struct
import subprocess
import sys
import unittest
from time import perf_counter_ns as now, process_time_ns as cpu

from scripts.decode_d51 import SOURCE as OBSERVER, digest, encode, read, require, save

from . import API, OUTPUT, PLAN, mode, registration, result
from .guard import STEPS, limits_for

ASR = OUTPUT / "asr"


def synthetic():
    from . import SOURCE

    for path in SOURCE.glob("*.py"):
        compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
    spec = importlib.util.spec_from_file_location("test_decode_d53", "tests/test_decode_d53.py")
    checks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checks)
    suite = unittest.defaultTestLoader.loadTestsFromModule(checks)
    count = suite.countTestCases()
    run = unittest.TextTestRunner(verbosity=2).run(suite)
    require(run.wasSuccessful() and run.testsRun == count == read(PLAN)["tests"] and not run.skipped,
            "incomplete D53 tests")
    folder = OUTPUT / "synthetic"
    from .hooks import extend

    (folder / "d51.hpp").write_text(extend((OBSERVER / "stage.hpp").read_text()))
    fixture = folder / "fixture"
    commands = [
        ["/usr/bin/c++", "-std=c++17", "-Wall", "-Wextra", "-pedantic", "-Werror", "-O1", "-UNDEBUG",
         "-I", str(folder), "-I", str(SOURCE), str(SOURCE / "fixtures.cpp"), "-o", str(fixture)],
        [str(fixture)],
    ]
    for command in commands:
        subprocess.run(command, check=True, stdin=subprocess.DEVNULL)
    return {"tests": count, "inference": False, "fixture": digest(fixture), "commands": commands}


def options(plan, arm, env):
    require(not {"D52_FRONTEND", "D52_RUNNER", "D53_EARLY", "D53_RUNNER", "MOONSHINE_ORT_SINGLE_THREAD"}.intersection(env),
            "conflicting native options")
    native, option, _ = mode(plan, arm)
    if native == "wheel":
        return {}
    result = {"D53_EARLY": str(int(arm == "early"))}
    if option is not None:
        result["D52_FRONTEND"] = option
    return result


def clock_lines(lines, seen):
    return [[seen.setdefault(line.line_id, len(seen)), struct.pack("<ff", line.start_time, line.duration).hex()]
            for line in lines]


def observer():
    spec = importlib.util.spec_from_file_location("scripts.decode_d51._observed53", OBSERVER / "observe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Observed(module.Observed):
        def begin(self):
            self.seen = {}
            return super().begin()

        def update(self, flags=0):
            transcript = super().update(flags)
            self.updates[-1]["line_clock"] = clock_lines(transcript.lines, self.seen)
            return transcript

        def close(self):
            super().close()
            require(hasattr(self.lib, "d53_read") == (self.arm != "wheel"), "wrong native arm")
            if self.arm != "wheel":
                take = self.lib.d53_read
                take.argtypes = (ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)
                take.restype = ctypes.c_size_t
                words = (ctypes.c_uint64 * 1024)()
                n = take(words, len(words))
                require(6 <= n <= len(words) and (n - 6) % 24 == 0 and not take(words, len(words)), "preview trace")
                self.evidence["preview"] = words[:n]

    module.API = API
    module.Observed = Observed
    return module


def child(index, plan):
    from guard_spoken_reasoning import THREAD_LIMITS

    require(os.getpgrp() == os.getppid() == int(os.environ["D53_RUNNER"]) and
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
        from scripts.decode_d52.worker import take

        observe = observer()
        import torch

        torch.set_num_threads(1)
        native, option, expected = mode(plan, arm)
        require(os.environ.get("D52_FRONTEND") == option and
                os.environ.get("D53_EARLY") == options(plan, arm, {}).get("D53_EARLY"), "treatment option")
        api = observe.select(native)
        info.update(threads=torch.get_num_threads(), import_ns=now() - start)
        for subject in ids:
            trace = {"variant": arm}
            try:
                observe.capture(native, q["ordered"][subject], plan, trace)
                from moonshine_voice.moonshine_api import _MoonshineLib

                lib = _MoonshineLib().lib
                if expected:
                    trace["frontend"] = take(lib, plan["branch"]["matched"] if arm == "early" else arm)
                else:
                    require(not hasattr(lib, "d52_take"), "unexpected parking dependency")
                    trace["frontend"] = 0
            finally:
                info["hashes"].append(save(directory / f"{subject}.json", trace))
            gc.collect()
        info.update(binary=observe.loaded(api, plan, native), status="complete")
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
    from .score import summarize

    report = summarize(plan, collected(plan), build)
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
        env = dict(os.environ) | options(plan, arm, os.environ) | {"D53_RUNNER": str(os.getpid())}
        subprocess.run([sys.executable, "-B", "-u", "-m", "scripts.decode_d53.worker", "pair", str(index)],
                       stdin=subprocess.DEVNULL, check=True, env=env)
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
    require(stage in STEPS and os.getpgrp() == os.getpid() and int(os.environ["D53_PARENT"]) == os.getppid()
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
