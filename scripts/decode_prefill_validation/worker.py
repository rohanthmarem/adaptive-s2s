from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
import traceback
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns, process_time_ns


def execute(ticket, spec, emit):
    start, cpu = perf_counter_ns(), process_time_ns()
    packages = {name: version(name) for name in spec["packages"]}
    if packages != spec["packages"]:
        raise RuntimeError("package_version")

    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from decode_kernels.analysis import valid
    from decode_qwen_conv import qwen, threads

    def runtime():
        valid(torch.get_num_threads() == torch.get_num_interop_threads() == 1
              and torch.version.git_version == spec["torch_git"]
              and Path(qwen.__file__).resolve() == Path(spec["transformers_source"]).resolve(),
              "thread_or_build")
        return dict(wall_ns=perf_counter_ns() - start, cpu_ns=process_time_ns() - cpu,
                    threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                    native_threads=threads(), peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    emit("startup", runtime() | {"packages": packages})
    if ticket["role"] == "checks":
        import unittest

        from test_decode_qwen_prefill_audit import Audit

        tests = unittest.defaultTestLoader.loadTestsFromTestCase(Audit)
        names = [test._testMethodName for test in tests]
        valid(names == spec["test_names"] and len(names) == spec["unit_tests"], "audit_test_inventory")
        result = unittest.TextTestRunner(stream=sys.stderr, failfast=True).run(tests)
        emit("tests", dict(names=names, tests=result.testsRun, errors=len(result.errors),
                           failures=len(result.failures), skipped=len(result.skipped)))
        valid(result.wasSuccessful() and not result.skipped and result.testsRun == len(names), "audit_unit")
    else:
        from decode_prefill_validation.study import run

        run(spec, ticket, emit)
    emit("finished", runtime())


def main():
    if (
        len(sys.argv) != 5 or sys.argv[1] not in ("checks", "pilot")
        or not sys.flags.isolated or not sys.dont_write_bytecode or os.getpgrp() != os.getpid()
        or os.getpriority(os.PRIO_PROCESS, 0) != 19
        or not all(os.environ.get(k) == "1" for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
                                                     "HF_DEACTIVATE_ASYNC_LOAD"))
    ):
        raise SystemExit("missing_guard")
    root = Path("experiments/decode/qwen_conv/d16c") / sys.argv[1]
    raw = (root / "protocol.json").read_bytes()
    spec = json.loads(raw)
    attempt = json.loads((root / "attempt.json").read_bytes())
    start, end = map(datetime.fromisoformat, spec["utc"])
    role = sys.argv[2]
    if (
        not start <= datetime.now(UTC) < end or role not in spec["roles"]
        or spec["phase"] != sys.argv[1] or sys.argv[3] != hashlib.sha256(raw).hexdigest()
        or attempt["supervisor"] != os.getppid() or attempt["protocol_sha256"] != sys.argv[3]
        or (root / "result.json").exists()
    ):
        raise SystemExit("guarded_slot_only")
    folder = Path(spec["journal_dir"])
    source = (folder / (role + ".permit.json")).read_bytes()
    ticket = json.loads(source)
    if (
        hashlib.sha256(source).hexdigest() != sys.argv[4] or ticket["role"] != role
        or ticket["supervisor"] != os.getppid() or ticket["protocol_sha256"] != sys.argv[3]
    ):
        raise SystemExit("invalid_permit")
    if spec["phase"] == "checks":
        if role != "checks" or not ticket["synthetic_only"] or not spec["synthetic_only"]:
            raise SystemExit("synthetic_only")
    elif (
        role == "checks" or not ticket["isa_verified"] or not ticket["probe_exact"]
        or hashlib.sha256(Path(spec["library"]).read_bytes()).hexdigest() != ticket["library_sha256"]
    ):
        raise SystemExit("invalid_binary_permit")
    sys.path[:0] = [str(Path(p).resolve()) for p in ("scripts", "tests", "src")]
    with (folder / (role + ".jsonl")).open("x") as stream:
        def emit(kind, row):
            print(json.dumps([kind, row], allow_nan=False, separators=(",", ":")), file=stream, flush=True)
            if kind in ("activity", "parity_complete", "finished"):
                print(kind, role, flush=True)
        try:
            execute(ticket, spec, emit)
        except BaseException as exc:
            stack = [[Path(frame.filename).name, frame.lineno, frame.name]
                     for frame in traceback.extract_tb(exc.__traceback__)[-6:]]
            emit("failure", dict(kind=type(exc).__name__, cause=str(exc)[:180], stack=stack))
            raise


if __name__ == "__main__":
    main()
