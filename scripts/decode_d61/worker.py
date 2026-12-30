from __future__ import annotations

import os
import resource
import signal
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

from scripts.reasoning_audio_repair.common import checkpoint, require

from .contract import INFERENCE, OUTPUT, PLAN, PROTOCOL_SHA, ROOT, SOURCE, STAGES
from .contract import interruption, protocol, read, registration, save
from .guard import admitted, preceding


def synthetic(report):
    import unittest

    for path in SOURCE.glob("*.py"):
        compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
    suite = unittest.defaultTestLoader.discover("tests", pattern="test_decode_d61*.py")
    count = suite.countTestCases()
    result = unittest.TextTestRunner(verbosity=2, failfast=True).run(suite)
    report.update(tests=result.testsRun, planned=count, inference=False,
                  failed=[case.id() for case, _ in result.failures + result.errors])
    require(result.wasSuccessful() and not result.skipped and result.testsRun == count == read(PLAN)["tests"],
            "synthetic_cases")


def execute(report, launch):
    stage = report["phase"]
    previous, history = preceding(stage, launch["plan"])
    require(previous == launch["previous"], "receipt_chain")
    if stage == "synthetic":
        synthetic(report)
        require(not {"torch", "numpy", "mlx", "mlx.core"}.intersection(sys.modules), "synthetic runtime")
    elif stage in INFERENCE:
        from .inputs import extract, extraction

        require(launch["preflight_ns"] > 0, "missing preflight")
        report["prior"] = interruption()
        if stage == "extract":
            extract(report)
        else:
            from scripts.local_gpu import acquire_gpu
            from .audit import review
            from .diagnostic import run

            approved = extraction(history["extract"][0])
            with acquire_gpu("D61 language only"):
                run(report, approved)
            report["analysis"] = review(report)["projection"]
    else:
        from .audit import collect

        collect(history, report)
        require(not {"torch", "numpy", "mlx", "mlx.core"}.intersection(sys.modules), "replay runtime")


def main(stage):
    require(stage in STAGES and sys.platform == "darwin" and Path.cwd() == ROOT
            and os.getpid() == os.getpgrp() and os.environ["D61_PARENT"] == str(os.getppid())
            and os.environ["MLX_ENABLE_TF32"] == "0" and "mlx" not in sys.modules
            and os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1", "guarded_worker")
    root = OUTPUT / stage
    path = root / "admission.json"
    launch = read(path)
    cap, bound = protocol()["limits"][stage]
    require(launch["mode"] == stage and launch["pid"] == os.getppid() and launch["study"] == "D61"
            and launch["limit"] == cap and launch["deadline"] == bound and launch["status"] == "admitted"
            and admitted(launch, True, cap, launch["after"], launch["swap_after"])
            and set(root.iterdir()) == {path}, "admission")
    start = perf_counter_ns()
    report = dict(study="D61", phase=stage, protocol_sha256=PROTOCOL_SHA, plan_sha256=launch["plan"],
                  admission=checkpoint(path), grant_to_worker_ns=start - launch["grant_ns"], status="stopped")

    def stop(signum, frame):
        raise InterruptedError("guard_signal")

    signal.signal(signal.SIGTERM, stop)
    sys.path[:0] = [str(ROOT / "scripts")]
    if stage in INFERENCE:
        sys.path[:0] = [str(ROOT / name) for name in (
            "src", "scripts", "out/e2v_study/lib", "out/encoder_v6/lib", "out/encoder_v6/apple_inference/lib",
        )]
    try:
        from guard_spoken_reasoning import THREAD_LIMITS
        require(all(os.environ[v] == "1" for v in THREAD_LIMITS) and os.environ["CUDA_VISIBLE_DEVICES"] == ""
                and os.environ["ONNX_PROVIDER"] == "CPUExecutionProvider", "worker environment")
        require(registration() == launch["plan"], "plan")
        execute(report, launch)
        require(registration() == launch["plan"] == report["plan_sha256"] and checkpoint(path) == report["admission"],
                "changed_plan")
        report["status"] = "complete"
    except BaseException as exc:
        report.update(error=type(exc).__name__, failure_lines=[])
        tb = exc.__traceback__
        while tb:
            report["failure_lines"].append([Path(tb.tb_frame.f_code.co_filename).name, tb.tb_lineno])
            tb = tb.tb_next
        raise SystemExit(1) from None
    finally:
        from guard_spoken_reasoning import usage

        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        footprint = usage(os.getpid())
        report.update(wall_ns=perf_counter_ns() - start, process_cpu_ns=process_time_ns(),
                      children_cpu_ns=round((children.ru_utime + children.ru_stime) * 1e9),
                      peak_child_rss_bytes=children.ru_maxrss,
                      peak_physical_bytes=max(footprint.physical_bytes, footprint.peak_physical_bytes),
                      peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if max(report["peak_physical_bytes"], report["peak_rss_bytes"] + report["peak_child_rss_bytes"]) > cap * 2**20:
            report.update(status="stopped", error="peak")
        save(root / "receipt.json", report)
    require(report["status"] == "complete", "worker_stopped")


if __name__ == "__main__":
    main(*sys.argv[1:])
