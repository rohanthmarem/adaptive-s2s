from __future__ import annotations

import os
import resource
import signal
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

from scripts.reasoning_audio_repair.common import checkpoint, require

from .contract import OUTPUT, PLAN, PROTOCOL_SHA, ROOT, SOURCE, STAGES, protocol, read, registration, save
from .guard import admitted, preceding


def synthetic(report):
    import unittest

    sys.path.insert(0, str(ROOT / "src"))
    for path in SOURCE.glob("*.py"):
        compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
    suite = unittest.defaultTestLoader.discover("tests", pattern="test_decode_d59*.py")
    count = suite.countTestCases()
    result = unittest.TextTestRunner(verbosity=2, failfast=True).run(suite)
    report.update(tests=result.testsRun, planned=count, inference=False,
                  failed=[case.id() for case, _ in result.failures + result.errors])
    require(not any(m in sys.modules for m in ("torch", "mlx", "mlx.core", "onnxruntime")), "synthetic_models")
    require(result.wasSuccessful() and not result.skipped and result.testsRun == count == read(PLAN)["tests"],
            "synthetic_cases")


def execute(report, launch, start):
    stage = report["phase"]
    previous, history = preceding(stage, launch["plan"])
    require(previous == launch["previous"], "receipt_chain")
    if stage == "synthetic":
        synthetic(report)
    elif stage in ("screen", "pace"):
        from .pace import run
        run(report, start, history)
    else:
        sys.path.insert(0, str(ROOT / "src"))
        from .audit import collect
        collect(history, report)


def main(stage):
    require(stage in STAGES and sys.platform == "darwin" and Path.cwd() == ROOT
            and os.getpid() == os.getpgrp() and os.environ["D59_PARENT"] == str(os.getppid())
            and os.environ["MLX_ENABLE_TF32"] == "0" and "mlx" not in sys.modules
            and os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1", "guarded_worker")
    root = OUTPUT / stage
    path = root / "admission.json"
    launch = read(path)
    cap, bound = protocol()["limits"][stage]
    require(launch["mode"] == stage and launch["pid"] == os.getppid() and launch["study"] == "D59"
            and launch["limit"] == cap and launch["deadline"] == bound and launch["status"] == "admitted"
            and admitted(launch, True, cap, launch["after"], launch["swap_after"])
            and set(root.iterdir()) == {path}, "admission")
    start = perf_counter_ns()
    report = dict(study="D59", phase=stage, protocol_sha256=PROTOCOL_SHA, plan_sha256=launch["plan"],
                  admission=checkpoint(path), grant_to_worker_ns=start - launch["grant_ns"], status="stopped")

    def stop(signum, frame):
        raise InterruptedError("guard_signal")

    signal.signal(signal.SIGTERM, stop)
    try:
        require(registration() == launch["plan"], "plan")
        execute(report, launch, start)
        require(registration() == launch["plan"] == report["plan_sha256"] and checkpoint(path) == report["admission"],
                "changed_plan")
        report["status"] = "matched"
    except BaseException as exc:
        report.update(error=type(exc).__name__, failure_lines=[])
        tb = exc.__traceback__
        while tb:
            report["failure_lines"].append([Path(tb.tb_frame.f_code.co_filename).name, tb.tb_lineno])
            tb = tb.tb_next
        raise SystemExit(1) from None
    finally:
        if stage in ("screen", "pace"):
            from .contract import ORDER
            from .metrics import disposition
            report["disposition"] = disposition(report.get("runs", []), 1 if stage == "screen" else len(ORDER))
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        report.update(wall_ns=perf_counter_ns() - start, process_cpu_ns=process_time_ns(),
                      children_cpu_ns=round((children.ru_utime + children.ru_stime) * 1e9),
                      peak_child_rss_bytes=children.ru_maxrss,
                      peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if report["peak_rss_bytes"] + report["peak_child_rss_bytes"] > cap * 2**20:
            report.update(status="stopped", error="peak")
        save(root / "receipt.json", report)
    require(report["status"] == "matched", "worker_stopped")


if __name__ == "__main__":
    main(*sys.argv[1:])
