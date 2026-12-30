from __future__ import annotations

import contextlib
import math
import os
import re
import resource
import signal
import subprocess
import sys
from dataclasses import astuple
from importlib.metadata import version
from pathlib import Path
from threading import Event
from time import monotonic, perf_counter_ns


ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from scripts.v6_sentence_preview_record import Journal, integer, read, require, sha, voice_runtime, write


def fresh():
    require(sys.platform == "darwin" and os.environ.get("MLX_ENABLE_TF32") == "0"
            and not any(name.split(".")[0] in {"mlx", "mlx_lm"} for name in sys.modules),
            "Launch from a fresh macOS process with MLX_ENABLE_TF32=0")


def idle():
    from scripts.decode_d18_shadow_admission import processes, worker

    kinds = [worker(cmd, state[0]) for _, _, state, _, _, cmd in processes().values()]
    require(not any(kinds), "Competing experiment or controller")


def validate(log, limits, active):
    index = int(active)
    require(
        integer(log["samples"], 1) and integer(log["peak_bytes"], 1)
        and log["peak_bytes"] < limits["cap_mib"] * 2**20
        and log["pressure"] == 1 and log["growth_mib"] == 0
        and log["swapouts"] == log["initial_swapouts"]
        and log["min_free_swap_mib"] >= limits["free_swap_mib"]
        and log["min_free_inactive_gib"] >= limits["free_inactive_gib"][index]
        and log["min_file_backed_gib"] >= limits["file_backed_gib"][index],
        "D39 M5 memory limit",
    )


class Guard:
    def __init__(self, limits):
        from scripts.decode_d18_supervision import Kernel

        self.kernel = Kernel()
        self.limits = limits
        self.low = math.inf
        self.log = {"samples": 0, "peak_bytes": 0, "growth_mib": 0, "worker_threads": 0}

    def observe(self, sample, active):
        require(all(math.isfinite(n) and n >= 0 for n in astuple(sample)), "Invalid kernel counters")
        log = self.log
        self.low = min(self.low, sample.swap_used_mib)
        log["samples"] += 1
        log["pressure"] = sample.pressure
        log["peak_bytes"] = max(log["peak_bytes"], sample.rss_bytes)
        log["growth_mib"] = max(log["growth_mib"], sample.swap_used_mib - self.low)
        log.setdefault("initial_swapouts", sample.swapouts)
        log["swapouts"] = sample.swapouts
        for key in ("free_inactive_gib", "file_backed_gib", "free_swap_mib"):
            value = getattr(sample, key)
            log["min_" + key] = min(log.get("min_" + key, value), value)
        validate(log, self.limits, active)

    def sample(self, proc=None, exited=False):
        from guard_spoken_reasoning import usage
        from scripts.decode_d18_supervision import group_memory

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if proc is not None:
            total, threads, _ = group_memory(proc, self.kernel)
            self.log["worker_threads"] = max(threads, self.log["worker_threads"])
            try:
                stats = usage(proc.pid)
            except OSError:
                if proc.poll() is None:
                    raise
            else:
                extra = max(0, stats.peak_physical_bytes - stats.resident_bytes,
                            stats.physical_bytes - stats.resident_bytes)
                total = max(total, stats.resident_bytes) + extra
            rss += total
        if exited:
            rss += resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        self.observe(self.kernel.read(rss), proc is not None or exited)

    def admit(self):
        idle()
        self.sample()
        start = monotonic()
        interval = self.limits["period_ms"] / 1000
        gate = Event()
        while monotonic() - start < self.limits["stable_s"]:
            gate.wait(interval)
            self.sample()
        idle()
        self.sample()
        self.log["stable_s"] = monotonic() - start
        self.log["admission"] = self.log.copy()


def stop(proc):
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=3)


def launch(folder, header, plan):
    fresh()
    sys.path.insert(0, str(ROOT / "scripts"))
    from guard_spoken_reasoning import environment

    machine = subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                                      stdin=subprocess.DEVNULL, timeout=3, text=True).strip()
    require(re.fullmatch(r"Apple M5(?: Max| Pro)?", machine), "Expected an M5")
    settings = plan["m5"]
    guard = Guard(settings["limits"])
    guard.admit()
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "source.json", header)
    env = environment() | {"D39_PARENT": str(os.getpid()), "D39_MACHINE": machine}
    started = monotonic()
    completed = False
    try:
        guard.sample()
        with subprocess.Popen(
            [sys.executable, "-IB", __file__, str(folder), sha(folder / "source.json")],
            env=env, stdin=subprocess.DEVNULL, start_new_session=True,
        ) as proc:
            try:
                while proc.poll() is None:
                    guard.sample(proc)
                    require(monotonic() - started < settings["budget_s"], "D39 worker timeout")
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=guard.limits["period_ms"] / 1000)
            finally:
                stop(proc)
            guard.sample(exited=True)
            require(proc.returncode == 0 and guard.log["worker_threads"] > 0, "D39 M5 worker failure")
            completed = True
    finally:
        write(folder / "guard.json", guard.log | {
            "completed": completed, "wall_s": monotonic() - started, "hardware": machine,
        })


def worker():
    start = perf_counter_ns()
    fresh()
    require(len(sys.argv) == 3 and os.getenv("D39_PARENT") == str(os.getppid())
            and sys.flags.isolated and Path.cwd() == ROOT, "D39 requires its M5 supervisor")
    folder = Path(sys.argv[1])
    source = sys.argv[2]
    path = folder / "source.json"
    require(folder == Path("out/decode/sentence_preview/m5") and sha(path) == source, "Wrong M5 launch")
    header = read(path)
    protocol = Path("experiments/decode/sentence_preview/plan.json")
    require(header["device"] == "m5" and sha(protocol) == header["protocol"], "M5 plan drift")
    plan = read(protocol)
    for name, pin in plan["sources"].items():
        require(sha(Path(name)) == pin, "D39 source changed at launch")
    sys.path[:0] = [str(ROOT / p) for p in (
        "src", "scripts", "out/e2v_study/lib", "out/encoder_v6/lib", "out/encoder_v6/apple_inference/lib",
    )]
    journal = Journal(folder, start, plan["m5"]["budget_s"])
    from scripts.v6_sentence_preview_native import run_m5

    voice_runtime()
    result = run_m5(guard=journal.guard, emit=journal.emit)
    resources = {
        "hardware": os.environ["D39_MACHINE"], "MLX_ENABLE_TF32": os.environ["MLX_ENABLE_TF32"],
        "packages": {name: version(name) for name in ("mlx", "mlx-lm", "torch", "transformers")},
    }
    journal.finish(source, resources, result)


if __name__ == "__main__":
    worker()
