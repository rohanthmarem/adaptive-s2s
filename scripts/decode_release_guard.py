from __future__ import annotations

import os
import re
import resource
import runpy
import signal
import subprocess
import sys
from pathlib import Path
from time import monotonic

from guard_spoken_reasoning import environment, pressure, usage
from spoken_reasoning import ROOT, encode
from synthesis_focus_guard import swap

CAP_MIB = 60


def sample():
    vm = subprocess.check_output(["vm_stat"], stdin=subprocess.DEVNULL, text=True, timeout=3)
    size = int(re.search(r"page size of (\d+) bytes", vm)[1]) / 2**20
    info = {k: int(v) for k, v in re.findall(r"^([^:\n]+):\s*(\d+)\.", vm, flags=re.MULTILINE)}
    return {
        "available": sum(info[key] for key in ("Pages free", "Pages purgeable", "Pages speculative", "Pages inactive"))
        * size,
        "immediate": (info["Pages free"] + info["Pages purgeable"]) * size,
        "backed": info["File-backed pages"] * size,
        "outs": info["Swapouts"],
    }


def competing():
    raw = subprocess.check_output(
        ["ps", "-axo", "pid=,rss=,%cpu=,comm="], stdin=subprocess.DEVNULL, text=True, timeout=3
    )
    for line in raw.splitlines():
        if not line.strip():
            continue
        pid, rss, cpu, command = line.split(None, 3)
        if int(pid) == os.getpid():
            continue
        name = Path(command).name.lower()
        if pid == os.environ.get("RELEASE_FOLD_PID") and "python" in name and int(rss) < 608 * 1024:
            continue
        if name in {"llama-server", "mlx_lm", "inkling", "inkling-opening", "whisper-cli"} or (
            (name == "ffmpeg" or "python" in name) and int(rss) >= 120 * 1024 and float(cpu) >= 1
        ):
            return int(pid)
    return None


def run(main):
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    os.environ.update(environment() | {"CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"})
    sys.dont_write_bytecode = True
    start = monotonic()
    initial, free = swap()
    initial_vm = sample()
    if (
        pressure() not in (1, 2)
        or free < 480
        or initial_vm["available"] < 6144
        or initial_vm["backed"] < 2700
        or (initial_vm["immediate"] < CAP_MIB and free < 900)
    ):
        raise SystemExit("Insufficient headroom for CPU replay")
    peak = growth = 0.0
    high = 0
    low = initial
    checked = -1

    def observe(*_):
        nonlocal peak, high, low, checked, growth
        used, left = swap()
        low = min(low, used)
        growth = max(growth, used - low)
        level = pressure()
        high = max(high, level)
        info = usage(os.getpid())
        peak = max(
            peak,
            max(
                info.resident_bytes,
                info.physical_bytes,
                info.peak_physical_bytes,
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            / 2**20,
        )
        if growth > 0 or left < 480 or level not in (1, 2) or peak >= CAP_MIB:
            raise SystemExit(f"Stopped for memory, level={level} growth={growth} peak={peak:.1f}")
        at = monotonic() - start
        if at > 45:
            raise SystemExit("CPU replay exceeded its time budget")
        if at - checked >= 0.5:
            checked = at
            if other := competing():
                raise SystemExit(f"Another local job is active, pid={other}")

    observe()
    signal.signal(signal.SIGALRM, observe)
    signal.setitimer(signal.ITIMER_REAL, 0.10, 0.10)
    try:
        return main()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        observe()
        delta = sample()["outs"] - initial_vm["outs"]
        print(
            encode(
                {
                    "nice": os.getpriority(os.PRIO_PROCESS, 0),
                    "pressure": high,
                    "peak_mib": round(peak, 2),
                    "swap_growth_mib": growth,
                    "swapouts": delta,
                    "elapsed_s": round(monotonic() - start, 3),
                }
            ),
            file=sys.stderr,
        )
        if delta:
            raise SystemExit("Swap activity detected during replay")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    sys.argv.pop(0)
    run(lambda: runpy.run_path(sys.argv[0], run_name="__main__"))
