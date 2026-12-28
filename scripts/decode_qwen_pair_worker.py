from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
import unittest
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, process_time


def execute(spec, emit):
    start, cpu = perf_counter(), process_time()
    packages = {name: version(name) for name in spec["packages"]}
    if packages != spec["packages"]:
        raise RuntimeError("package_version")
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    import decode_qwen_conv as conv
    from decode_kernels.analysis import valid

    def runtime():
        valid(torch.get_num_threads() == torch.get_num_interop_threads() == 1
              and torch.version.git_version == spec["torch_git"]
              and Path(conv.qwen.__file__).resolve() == Path(spec["transformers_source"]).resolve(),
              "thread_or_build")
        return dict(wall_s=perf_counter() - start, cpu_s=process_time() - cpu,
                    threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                    native_threads=conv.threads(), peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    emit("startup", runtime() | {"packages": packages})
    if spec["phase"] == "checks":
        from test_decode_qwen_pair import Pairing

        tests = unittest.defaultTestLoader.loadTestsFromTestCase(Pairing)
        names = [test._testMethodName for test in tests]
        result = unittest.TextTestRunner(stream=sys.stderr, verbosity=1).run(tests)
        emit("checks", dict(names=names, tests=result.testsRun, errors=len(result.errors),
                            failures=len(result.failures), skipped=len(result.skipped)))
        valid(result.wasSuccessful() and not result.skipped and result.testsRun == spec["unit_tests"],
              "synthetic_checks")
    else:
        from decode_qwen_pair_model import run

        run(spec, emit)
    emit("finished", runtime())


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in ("checks", "pilot"):
        raise SystemExit("missing_guard")
    folder = Path("experiments/decode/qwen_conv/d14") / sys.argv[1]
    raw = (folder / "protocol.json").read_bytes()
    spec = json.loads(raw)
    attempt = json.loads((folder / "attempt.json").read_bytes())
    start, end = map(datetime.fromisoformat, spec["utc"])
    if (
        not start <= datetime.now(UTC) < end or not sys.flags.isolated or not sys.dont_write_bytecode
        or spec["phase"] != sys.argv[1] or sys.argv[2:] != [hashlib.sha256(raw).hexdigest(), str(os.getppid())]
        or os.getpgrp() != os.getpid() or attempt["supervisor"] != os.getppid()
        or attempt["protocol_sha256"] != sys.argv[2] or (folder / "result.json").exists()
        or not all(os.environ.get(k) == "1" for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
                                                     "HF_DEACTIVATE_ASYNC_LOAD"))
        or os.getpriority(os.PRIO_PROCESS, 0) != 19
    ):
        raise SystemExit("guarded_slot_only")
    sys.path[:0] = [str(Path(p).resolve()) for p in ("scripts", "tests", "src")]
    journal = Path(spec["journal"])
    journal.parent.mkdir(parents=True, exist_ok=True)
    with journal.open("x") as stream:
        def emit(kind, row):
            print(json.dumps([kind, row], separators=(",", ":"), allow_nan=False), file=stream, flush=True)
            if kind == "activity":
                print("activity", *row, flush=True)
            else:
                print(kind, flush=True)

        try:
            execute(spec, emit)
        except BaseException as exc:
            emit("failure", {"type": type(exc).__name__, "message": str(exc)[:180]})
            raise


if __name__ == "__main__":
    main()
