from __future__ import annotations

import argparse
import json
import os
import resource
import signal
import subprocess
import sys
import tempfile
import unittest
from contextlib import suppress
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

from scripts.synthesis_fast.__main__ import committed, git, pool, terminate
from scripts.synthesis_fast.guard import INTERVAL_S, ROOT, STABLE_S, THREAD_LIMITS, Slot
from scripts.synthesis_fast.study import checksum, persist

from .plan import CAP_MIB, FROZEN_FAST, RESULTS, digest, registration, sources
from .score import jobs, score, seal, selection

MODULE = "scripts.synthesis_margin"


class MarginSlot(Slot):
    def check(self, peak=0, launch=False):
        if peak >= CAP_MIB:
            raise SystemExit(f"Stopped at {peak:.1f} MiB, cap {CAP_MIB}")
        super().check(peak, launch)

    def summary(self):
        return super().summary() | {"rss_cap_mib": CAP_MIB}

    def supervise(self, request):
        if not self.ready:
            raise RuntimeError("Run the memory preflight first")
        self.check(launch=True)
        stats = dict(peak_rss_mib=0, peak_physical_mib=0, min_available_gib=self.last.available_gib,
                     min_swap_mib=self.last.swap_free_mib, growth_mib=0)
        env = self.env | dict(SYNTHESIS_MARGIN_PARENT=str(os.getpid()), CUDA_VISIBLE_DEVICES="",
                              SYNTHESIS_FAST_START_NS=str(perf_counter_ns()))
        child = subprocess.Popen([sys.executable, "-B", "-m", MODULE, "worker", "--job", str(request)],
                                 cwd=ROOT, start_new_session=True, stdin=subprocess.DEVNULL, env=env)
        try:
            while child.poll() is None:
                rss, physical = self.system.memory(child.pid)
                self.check(max(rss, physical))
                stats["peak_rss_mib"] = max(stats["peak_rss_mib"], rss)
                stats["peak_physical_mib"] = max(stats["peak_physical_mib"], physical)
                stats["min_available_gib"] = min(stats["min_available_gib"], self.last.available_gib)
                stats["min_swap_mib"] = min(stats["min_swap_mib"], self.last.swap_free_mib)
                stats["growth_mib"] = max(stats["growth_mib"], self.last.swap_used_mib - self.low)
                try:
                    child.wait(timeout=INTERVAL_S)
                except subprocess.TimeoutExpired:
                    pass
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, child.args)
            peaks = sum(resource.getrusage(who).ru_maxrss for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
            self.check(peaks / 2**20)
        finally:
            if child.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            self.history.append(stats)


def perform(request):
    if os.environ.get("SYNTHESIS_MARGIN_PARENT") != str(os.getppid()):
        raise SystemExit("Run jobs under a live margin supervisor")
    from . import graph, render

    job = json.loads(request.read_text())
    directory = request.parent
    work = directory.parent.parent
    if job["kind"] == "build":
        graph.build(work)
    elif job["kind"] == "verify":
        graph.verify(work)
    elif job["kind"] == "test":
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_synthesis_margin.py")
        result = unittest.TextTestRunner().run(suite)
        if result.skipped or not result.wasSuccessful() or result.testsRun == 0:
            raise SystemExit("Margin verification failed")
        persist(directory / "record.json", dict(passed=result.testsRun))
    elif job["kind"] == "block":
        persist(directory / "record.json", render.block(work, directory, job))
    elif job["kind"] == "cancel":
        persist(directory / "record.json", render.cancel_probe(work, job["arm"]))
    elif job["kind"] == "score":
        persist(directory / "record.json", score(work, job))
    else:
        raise ValueError("Unknown margin job")


def run(slot, folder, job, destination=None):
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        current = Path(tmp)
        request = current / "job.json"
        persist(request, job)
        slot.supervise(request)
        if destination:
            current.rename(destination)
            return None
        result = current / "record.json"
        return json.loads(result.read_text()) if result.exists() else None


def trial(work, split, slot, original, previous):
    folder = work / split
    folder.mkdir(exist_ok=True)
    history = folder / "slots"
    history.mkdir(exist_ok=True)
    earlier = [json.loads(path.read_text()) for path in sorted(history.glob("*.json"))]
    snapshot = history / f"{len(earlier):04d}.json"

    def checkpoint(identity, completed):
        pending = snapshot.with_suffix(".tmp")
        pending.write_text(json.dumps(dict(identity=identity, completed=completed, guard=slot.summary())))
        pending.replace(snapshot)

    if not (work / "bundles").exists():
        if previous:
            raise ValueError("Keep the locked development bundles")
        run(slot, folder, {"kind": "build"})
    run(slot, folder, {"kind": "verify"})
    bundles = json.loads((work / "bundles/verified.json").read_text())
    if previous and previous["bundles"] != bundles:
        raise ValueError("Incompatible development bundles")
    tests = run(slot, folder, {"kind": "test"}) if not previous else previous["tests"]
    choice = previous["selected"] if previous else None
    experiment = dict(
        split=split, source_sha256=original, protocol_sha256=digest(RESULTS / "protocol.json"),
        bundles=bundles, development_sha256=checksum(previous) if previous else None,
    )
    identity = checksum(experiment)
    if any(entry["identity"] != identity for entry in earlier):
        raise ValueError("Guard history refers to a different experiment")
    sequence = list(jobs(split, choice))
    print(f"Verified controls and {bundles['kernel']['independent_float64_comparisons']} kernel cases", flush=True)
    for index, (name, description) in enumerate(sequence):
        saved = folder / name
        request = description | {"identity": identity}
        if saved.exists():
            if json.loads((saved / "job.json").read_text()) != request:
                raise ValueError("Checkpoint from a different experiment")
            continue
        run(slot, folder, request, saved)
        checkpoint(identity, index + 1)
        if (index + 1) % 12 == 0 or index + 1 == len(sequence):
            print(split, index + 1, "/", len(sequence), "jobs", slot.summary()["elapsed_s"], "s", flush=True)
    frozen = seal(folder, split, choice, identity)
    sealed = folder / "locked.json"
    if not sealed.exists():
        persist(sealed, frozen)
    if json.loads(sealed.read_text()) != frozen:
        raise RuntimeError("Changed observations after the sealed render")
    print("Locked render records before audio evaluation", frozen, flush=True)
    results = run(slot, folder, dict(kind="score", split=split, selection=choice, identity=identity, seal=frozen))
    if sources() != original or frozen != seal(folder, split, choice, identity):
        raise RuntimeError("Source or observations changed during the trial")
    checkpoint(identity, len(sequence))
    result = dict(
        **experiment, **results, tests=tests, locked=frozen, guard=slot.summary(), earlier_slots=earlier,
        source_commit=git("log", "-1", "--format=%H", "--", *original),
        ended_utc=datetime.now(timezone.utc).isoformat(), versions={key: version(key) for key in (
            "numpy", "kokoro-onnx", "onnxruntime", "faster-whisper", "ctranslate2", "soxr",
        )},
    )
    persist(RESULTS / (split + ".json"), result)
    print("Decision", result["selected"], "passed reserved", results["useful"], flush=True)
    for arm, metrics in result["candidates"].items():
        print(arm, metrics["quality_failures"], metrics["time_failures"],
              {key: x["ratio"] for key, x in metrics["compared"]["accelerate"]["timings"].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Duration-guided silent margin experiment")
    parser.add_argument("stage", choices=("register", "development", "reserved", "worker"))
    parser.add_argument("--job", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--start", type=datetime.fromisoformat)
    parser.add_argument("--until", type=datetime.fromisoformat)
    args = parser.parse_args()
    if args.stage == "worker":
        perform(args.job)
        return
    path = RESULTS / "protocol.json"
    if args.stage == "register":
        RESULTS.mkdir(parents=True, exist_ok=True)
        persist(path, registration())
        print(digest(path))
        return
    if not args.work or any(t is None or t.tzinfo is None for t in (args.start, args.until)):
        parser.error("Provide a private scratch directory and an explicit time window")
    if not args.start <= datetime.now(timezone.utc) < args.until:
        raise SystemExit("Outside the assigned CPU window")
    if (RESULTS / (args.stage + ".json")).exists():
        raise SystemExit("Refusing to overwrite an observed result")
    if committed(path) != registration() or digest(RESULTS.parent / "fast/reserved.json") != FROZEN_FAST:
        raise ValueError("Changed registration or reference study")
    original = sources()
    git("ls-files", "--error-unmatch", "--", *original)
    if git("diff", "--name-only", "HEAD", "--", *original):
        raise SystemExit("Commit the implementation before measurement")
    previous = None
    if args.stage == "reserved":
        previous = committed(RESULTS / "development.json")
        if (not previous["controls_ok"] or not previous["selected"] or
                previous["selected"] != selection(previous["candidates"]) or
                previous["source_sha256"] != original or previous["protocol_sha256"] != digest(path)):
            raise SystemExit("No qualifying frozen development selection")
    work = args.work.resolve()
    if work.is_relative_to(ROOT):
        parser.error("Temporary waveforms stay outside the checkout")
    if not work.is_dir() or work.stat().st_uid != os.getuid() or work.stat().st_mode & 0o077:
        parser.error("Use a private existing directory created by mktemp -d")
    if (args.until - datetime.now(timezone.utc)).total_seconds() < STABLE_S + 2:
        raise SystemExit("Insufficient preflight time")
    os.environ.update(dict.fromkeys(THREAD_LIMITS, "1"))
    signal.signal(signal.SIGTERM, terminate)
    os.setpriority(os.PRIO_PROCESS, 0, max(10, os.getpriority(os.PRIO_PROCESS, 0)))
    pool()
    home = work / "home"
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    slot = MarginSlot(args.until, home)
    slot.preflight()
    trial(work, args.stage, slot, original, previous)


if __name__ == "__main__":
    main()
