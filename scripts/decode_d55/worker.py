from __future__ import annotations

import os
import resource
import signal
import sys
from time import perf_counter_ns as now, process_time_ns as cpu

from . import OUTPUT, PLAN, ROOT, STAGES, digest, read, registration, require, save
from .guard import bounds, preceding


def synthetic():
    import io
    import unittest

    for path in (ROOT / "scripts/decode_d55").glob("*.py"):
        compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
    suite = unittest.defaultTestLoader.discover("tests", pattern="test_decode_d55*.py")
    count = suite.countTestCases()
    run = unittest.TextTestRunner(stream=io.StringIO(), failfast=True).run(suite)
    for test, _ in run.errors + run.failures:
        print("failed", test.id(), flush=True)
    require(run.wasSuccessful() and run.testsRun == count == read(PLAN)["tests"] and not run.skipped,
            "synthetic checks")
    return dict(tests=count, inference=False)


def action(stage, admission):
    assignment = admission["assignment"]
    previous, rows = preceding(stage, assignment)
    require(previous == admission["previous"], "previous stage")
    if stage == "synthetic":
        return synthetic()
    if stage == "inventory":
        from .inventory import inventory
        return inventory()
    if stage == "verify":
        from .audit import verify
        return verify(rows, assignment)

    require(os.environ.get("MLX_ENABLE_TF32") == "0" and "mlx" not in sys.modules and
            os.environ.get("HF_HUB_OFFLINE") == os.environ.get("TRANSFORMERS_OFFLINE") == "1",
            "fresh offline process")
    sys.path[:0] = [str(ROOT / name) for name in (
        "src", "scripts", "out/e2v_study/lib", "out/encoder_v6/lib", "out/encoder_v6/apple_inference/lib",
    )]
    from .audit import replay
    from .delivery import resident
    from .inventory import schedule
    from .receipts import Journal

    plan = admission["plan"]
    order = schedule(rows, int(stage[-1]))
    journal = Journal(OUTPUT / stage, stage, plan, assignment)
    report = resident(rows, [list(pair) for pair in order], journal)
    replay(stage, plan, assignment, rows, report)
    return report


def worker(args):
    stage, = args
    require(stage in STAGES and os.getpid() == os.getpgrp() and int(os.environ["D55_PARENT"]) == os.getppid(),
            "guarded session")
    root = OUTPUT / stage
    launched = root / "admission.json"
    admission = read(launched)
    require(admission["stage"] == stage and admission["pid"] == os.getppid() and
            admission["limits"] == bounds(stage) and admission["status"] == "stopped"
            and not (root / "guard.json").exists() and not (root / "receipt.json").exists(),
            "admission")
    start, before = now(), cpu()
    report = dict(stage=stage, plan=admission["plan"], admission=digest(launched), status="stopped")

    def stop(signum, frame):
        raise InterruptedError("guard signal")

    signal.signal(signal.SIGTERM, stop)
    try:
        if stage.startswith("block"):
            with open(os.devnull, "wb") as sink:
                os.dup2(sink.fileno(), 1)
                os.dup2(sink.fileno(), 2)
        require(registration() == report["plan"], "changed plan")
        report["data"] = action(stage, admission)
        require(registration() == report["plan"] and digest(launched) == report["admission"], "source change")
        report["peak_self"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report["peak_child"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        require(0 < report["peak_self"] + report["peak_child"] <= bounds(stage)["mib"] * 2**20, "peak")
        report["status"] = "complete"
    except BaseException as failure:
        report["error"] = type(failure).__name__
        report["trace"] = []
        tb = failure.__traceback__
        while tb:
            path = os.path.basename(tb.tb_frame.f_code.co_filename)
            report["trace"].append([path, tb.tb_lineno])
            tb = tb.tb_next
        raise SystemExit(1) from None
    finally:
        report.update(wall_ns=now() - start, cpu_ns=cpu() - before)
        save(root / "receipt.json", report)


if __name__ == "__main__":
    worker(sys.argv[1:])
