from __future__ import annotations

import argparse
import json
import os
import signal
import tempfile
import unittest
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from scripts.synthesis_fast.__main__ import terminate
from scripts.synthesis_fast.bundle import ROOT, digest
from scripts.synthesis_fast.study import checksum, persist

from .guard import Guard, utc
from .study import DILATIONS, PIN, RESULTS, RULES, jobs, routing, seal, verify_sources


def worker(path):
    if os.environ.get("FOURIER_PARENT") != str(os.getppid()):
        raise SystemExit("A monitored local job is required")
    from . import bundle, probe, render, score

    job = json.loads(path.read_text())
    kind = job["kind"]
    directory = path.parent
    work = directory.parent.parent if kind in ("block", "cancel") else directory.parent
    if kind == "tests":
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_synthesis_fourier.py")
        result = unittest.TextTestRunner().run(suite)
        if result.skipped or not result.testsRun or not result.wasSuccessful():
            raise SystemExit("Development checks failed")
        record = dict(passed=result.testsRun)
    elif kind == "controls":
        record = bundle.original(work)
    elif kind == "compile":
        record = bundle.compile_library(work)
    elif kind == "accuracy":
        record = probe.accuracy(work)
    elif kind == "kernel":
        record = probe.benchmark(work)
    elif kind == "variant":
        record = bundle.variant(work, job["arm"], job["thresholds"])
    elif kind == "profile":
        record = render.measure_profile(work, job)
    elif kind == "block":
        record = render.block(work, directory, job)
    elif kind == "cancel":
        record = render.interrupt(work, job["arm"])
    elif kind == "score":
        record = score.score(work, job)
    else:
        raise ValueError("Unexpected worker job")
    persist(directory / "record.json", record)


def run(slot, folder, job, saved=None):
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        target = Path(tmp)
        request = target / "job.json"
        persist(request, job)
        slot.supervise(request)
        if saved:
            target.rename(folder / saved)
            return
        return json.loads((target / "record.json").read_text())


def controls(slot, stage, manifest):
    manifest["tests"] = run(slot, stage, dict(kind="tests"))
    manifest["original"] = run(slot, stage, dict(kind="controls"))
    manifest["compiled"] = run(slot, stage, dict(kind="compile"))
    accuracy = run(slot, stage, dict(kind="accuracy"))
    manifest["accuracy"] = accuracy
    print("Accuracy", {k: v for k, v in accuracy.items() if k not in ("rows", "impulses")}, flush=True)
    if not accuracy["passed"]:
        return False
    kernel = run(slot, stage, dict(kind="kernel"))
    if routing(kernel["shapes"]) != kernel["minimum"]:
        raise ValueError("Changed fallback selection")
    manifest["kernel"] = kernel
    thresholds = kernel["profile_minimum"]
    print("Routing", kernel["minimum"], "eligible", kernel["eligible"], flush=True)
    variants = {"direct": {str(d): 0 for d in DILATIONS}, "candidate": thresholds}
    manifest["variants"] = {
        arm: run(slot, stage, dict(kind="variant", arm=arm, thresholds=minimum))
        for arm, minimum in variants.items()
    }
    for i, arm in enumerate(RULES["profile"]["order"]):
        run(slot, stage, dict(kind="profile", arm=arm, thresholds=variants[arm]), f"profile-{i}")
    from .score import summarize_profiles

    summary = summarize_profiles(stage)
    print("Instrumentation", summary["operator_ratio"], summary["ratio_by_dilation"], flush=True)
    manifest["profile_hashes"] = [digest(stage / f"profile-{i}" / "record.json") for i in range(4)]
    return True


def panel(slot, stage, manifest):
    directory = stage / "panel"
    directory.mkdir()
    identity = dict(sha256=checksum(manifest), thresholds=manifest["kernel"]["profile_minimum"],
                    eligible=manifest["kernel"]["eligible"])
    requests = list(jobs())
    for index, (name, job) in enumerate(requests, 1):
        run(slot, directory, job | dict(identity=identity), name)
        if index % 15 == 0 or index == len(requests):
            print("Panel", index, "/", len(requests), "elapsed", round((utc() - slot.started).total_seconds(), 1), flush=True)
    sealed = seal(directory, identity)
    persist(stage / "locked.json", sealed)
    print("Sealed", sealed, flush=True)
    results = run(slot, stage, dict(kind="score", identity=identity, seal=sealed))
    if seal(directory, identity) != sealed or manifest["profile_hashes"] != [
            digest(stage / f"profile-{i}" / "record.json") for i in range(4)]:
        raise ValueError("Records changed during scoring")
    return results | dict(locked=sealed)


def verify_git(slot, source):
    def git(*args):
        return slot.command("git", ["git", *args], capture=True).strip()

    git("ls-files", "--error-unmatch", "--", *source)
    if git("diff", "--name-only", "HEAD", "--", *source):
        raise ValueError("Commit all inputs before measuring")
    return git("log", "-1", "--format=%H", "--", *source)


def development(args):
    work = args.work.resolve()
    if (work.is_relative_to(ROOT) or not work.is_dir() or
            work.stat().st_uid != os.getuid() or work.stat().st_mode & 0o077):
        raise ValueError("Use a private scratch directory outside the checkout")
    result = RESULTS / f"{args.run}.json"
    if result.exists():
        raise SystemExit("A registered result cannot be overwritten")
    signal.signal(signal.SIGTERM, terminate)
    os.setpriority(os.PRIO_PROCESS, 0, max(10, os.getpriority(os.PRIO_PROCESS, 0)))
    stage = work / args.run
    if stage.exists():
        raise SystemExit("Keep the prior data and use a fresh stage")
    slot = Guard(work, args.start, args.until)
    slot.preflight()
    source = verify_sources()
    if args.run == "secondary":
        lock = RESULTS / "secondary_protocol.json"
        base = RESULTS / "primary.json"
        spec = json.loads(lock.read_text())
        if spec["primary_sha256"] != digest(base) or json.loads(base.read_text())["development_gates_passed"]:
            raise ValueError("A separate failed development comparison must precede a new trial")
        source[str(lock.relative_to(ROOT))] = digest(lock)
    commit = verify_git(slot, source)
    stage.mkdir()
    manifest = dict(
        run=args.run, split="development", source_sha256=source, source_commit=commit,
        protocol_sha256=PIN, held_access=False, promotion=False,
        weight_preparation="fresh_from_original_weights_in_each_session_constructor_counted_in_cold_wall_and_cpu",
        versions={k: version(k) for k in ("numpy", "onnxruntime", "kokoro-onnx", "soxr", "faster-whisper", "ctranslate2")},
    )
    if controls(slot, stage, manifest):
        measurements = panel(slot, stage, manifest)
    else:
        measurements = dict(development_gates_passed=False, time_failures=[], quality_failures=["native_accuracy"])
    if any(digest(ROOT / path) != expected for path, expected in source.items()):
        raise ValueError("Changed implementation during evaluation")
    report = manifest | measurements | dict(guard=slot.summary())
    persist(result, report)
    print(result.name, digest(result), "passed", report["development_gates_passed"], flush=True)
    print("Quality", report["quality_failures"], "timing", report["time_failures"], flush=True)
    print("Finished", utc().isoformat(), "peak MiB", slot.peak_rss, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Development-only overlap-save comparison")
    parser.add_argument("stage", choices=("worker", "development"))
    parser.add_argument("--job", type=Path)
    parser.add_argument("--start", type=datetime.fromisoformat)
    parser.add_argument("--until", type=datetime.fromisoformat)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--run", choices=("primary", "secondary"), default="primary")
    args = parser.parse_args()
    if args.stage == "worker" and args.job is not None:
        worker(args.job)
    elif args.stage == "development" and all((args.work, args.start, args.until)):
        development(args)
    else:
        parser.error("Missing private directory or time window")


if __name__ == "__main__":
    main()
