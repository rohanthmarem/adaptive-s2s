from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import get_clock_info, perf_counter, process_time


def emit(stage, values):
    print(stage, json.dumps(values, separators=(",", ":"), allow_nan=False), flush=True)


def main():
    root = Path("experiments/decode/qwen_conv/d13b")
    plan = (root / "protocol.json").read_bytes()
    stamp = json.loads((root / "attempt.json").read_bytes())
    spec = json.loads(plan)
    start, end = map(datetime.fromisoformat, spec["utc"])
    if (
        not start <= datetime.now(UTC) < end or not sys.flags.isolated or not sys.dont_write_bytecode
        or sys.argv[1:] != [hashlib.sha256(plan).hexdigest(), str(os.getppid())]
        or os.getpgrp() != os.getpid() or stamp["supervisor"] != os.getppid()
        or stamp["protocol_sha256"] != sys.argv[1] or (root / "result.json").exists()
        or os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1"
        or os.getpriority(os.PRIO_PROCESS, 0) != 19
    ):
        raise SystemExit("guarded synthetic slot only")
    sys.path[:0] = [str(Path("scripts").resolve()), str(Path("tests").resolve())]
    packages = {name: version(name) for name in spec["packages"]}
    if packages != spec["packages"]:
        raise SystemExit("package version changed")
    wall, cpu = perf_counter(), process_time()
    print("importing", flush=True)

    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    import decode_qwen_conv as trial
    from test_decode_qwen_conv import screen

    if (
        torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1
        or torch.version.git_version != spec["torch_git"] or trial.CHANNELS != spec["channels"]
        or trial.BREAK_EVEN_NS != spec["break_even_ns"]
        or Path(trial.qwen.__file__).resolve() != Path(spec["transformers_source"]).resolve()
    ):
        raise SystemExit("unregistered runtime")
    emit("startup", dict(wall_s=perf_counter() - wall, cpu_s=process_time() - cpu, packages=packages,
                         threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                         clocks={key: vars(get_clock_info(key)) for key in ("perf_counter", "process_time", "thread_time")},
                         native_threads=trial.threads(), peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    with torch.inference_mode():
        wall, cpu = perf_counter(), process_time()
        validation = screen()
        validation.update(wall_s=perf_counter() - wall, cpu_s=process_time() - cpu)
        emit("validation", validation)

        def progress(mirror, block, count):
            print("activity", mirror, block, count, flush=True)

        wall, cpu = perf_counter(), process_time()
        result = trial.compare(validation["exact"], progress)
        result.update(wall_s=perf_counter() - wall, cpu_s=process_time() - cpu,
                      peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
            raise RuntimeError("thread settings changed")
        emit("measurement", result)


if __name__ == "__main__":
    main()
