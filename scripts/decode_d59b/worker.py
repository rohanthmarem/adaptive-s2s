from __future__ import annotations

import os
import resource
import signal
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

from scripts.reasoning_audio_repair.common import checkpoint, encoded, require, sha

from .contract import ORDER, OUTPUT, PLAN, PROTOCOL_SHA, PUBLIC, RESULT, ROOT, SOURCE, STAGES, TEST
from .contract import protocol, raw, read, registration, save
from .guard import admitted, envelope, packet, preceding, precondition


def synthetic(report):
    import unittest

    from scripts.decode_d59.worker import synthetic as frozen_tests

    frozen_tests(report)
    for path in SOURCE.glob("*.py"):
        compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
    suite = unittest.TestLoader().discover("tests", pattern=TEST.name)
    result = unittest.TextTestRunner(verbosity=2, failfast=True).run(suite)
    report.update(frozen_tests=report["tests"], additional_tests=result.testsRun,
                  tests=report["tests"] + result.testsRun, planned=report["planned"] + suite.countTestCases(),
                  failed=[case.id() for case, _ in result.failures + result.errors])
    require(result.wasSuccessful() and not result.skipped and report["tests"] == report["planned"] == read(PLAN)["tests"]
            and not any(m in sys.modules for m in ("torch", "mlx", "mlx.core", "onnxruntime")), "synthetic_cases")


def publish(report):
    value = read(RESULT)
    digest = sha(raw(RESULT))
    require(digest == report["result_sha256"] and value["plan_sha256"] == report["plan_sha256"]
            and value["protocol_sha256"] == PROTOCOL_SHA and value["decision"] == report["decision"], "engine_result")
    public = envelope(value) | {"engine_sha256": digest, "decision": value["decision"], "prior_pooled": False}
    if report["phase"] == "export":
        save(PUBLIC, public)
    payload = encoded(public) + b"\n"
    require(raw(PUBLIC) == payload, "publication_replay")
    report.update(engine_sha256=digest, result_sha256=sha(payload))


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
        publish(report)


def main(stage):
    require(stage in STAGES and sys.platform == "darwin" and Path.cwd() == ROOT and sys.dont_write_bytecode
            and os.getpid() == os.getpgrp() and os.environ["D59B_PARENT"] == str(os.getppid())
            and os.environ["MLX_ENABLE_TF32"] == "0" and "mlx" not in sys.modules
            and os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1", "guarded_worker")
    root = OUTPUT / stage
    path = root / "admission.json"
    launch, admission = packet(path)
    cap, bound = protocol()["limits"][stage]
    precondition(launch["before"], cap, launch["initial"], launch["swap_initial"])
    require(launch["mode"] == stage and launch["pid"] == os.getppid() and launch["limit"] == cap
            and launch["deadline"] == bound and launch["status"] == "admitted"
            and admitted(launch, True, cap, launch["after"], launch["swap_after"])
            and set(root.iterdir()) == {path}, "admission")
    start = perf_counter_ns()
    report = dict(study="D59", phase=stage, protocol_sha256=PROTOCOL_SHA, plan_sha256=launch["plan"],
                  admission=admission, grant_to_worker_ns=start - launch["grant_ns"], status="stopped")

    def stop(signum, frame):
        raise InterruptedError("guard_signal")

    signal.signal(signal.SIGTERM, stop)
    try:
        require(registration() == launch["plan"], "plan")
        execute(report, launch, start)
        require(registration() == launch["plan"] == report["plan_sha256"] and checkpoint(path) == admission,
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
            from .metrics import disposition
            report["disposition"] = disposition(report.get("runs", []), 1 if stage == "screen" else len(ORDER))
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        report.update(wall_ns=perf_counter_ns() - start, process_cpu_ns=process_time_ns(),
                      children_cpu_ns=round((children.ru_utime + children.ru_stime) * 1e9),
                      peak_child_rss_bytes=children.ru_maxrss,
                      peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if report["peak_rss_bytes"] + report["peak_child_rss_bytes"] > cap * 2**20:
            report.update(status="stopped", error="peak")
        save(root / "receipt.json", envelope(report))
    require(report["status"] == "matched", "worker_stopped")


if __name__ == "__main__":
    main(*sys.argv[1:])
