from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments/synthesis/fourier"


def window():
    registration = json.loads((RESULTS / "held_protocol.json").read_text())["guard"]
    start, end = (datetime.fromisoformat(registration[k]) for k in ("start", "until"))
    if not start <= datetime.now(timezone.utc) < end:
        raise SystemExit("The registered local evaluation window is not active")
    return start, end


def worker(path):
    if os.environ.get("FOURIER_PARENT") != str(os.getppid()):
        raise SystemExit("A supervised evaluation process is required")
    from scripts.synthesis_fast.study import persist
    from scripts.synthesis_fourier import __main__ as frozen

    from . import render, score, study

    job = json.loads(path.read_text())
    directory = path.parent
    kind = job["kind"]
    if kind in ("controls", "compile", "accuracy", "variant"):
        return frozen.worker(path)
    if kind == "tests":
        suite = unittest.TestSuite(unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern=pattern)
                                   for pattern in ("test_synthesis_fourier.py", "test_synthesis_fourier_holdout.py"))
        result = unittest.TextTestRunner().run(suite)
        if result.skipped or not result.testsRun or not result.wasSuccessful():
            raise SystemExit("The frozen benchmark checks failed")
        record = dict(passed=result.testsRun)
    elif kind == "overlap":
        record = study.material()
    elif kind == "block":
        record = render.block(directory.parent.parent, directory, job)
    elif kind == "cancel":
        record = render.interruptions(directory.parent.parent, job["arm"])
    elif kind == "score":
        record = score.score(directory.parent, job)
    else:
        raise ValueError("Unexpected benchmark stage")
    persist(directory / "record.json", record)


def prepare(slot, stage):
    from scripts.synthesis_fast.study import checksum, persist
    from scripts.synthesis_fourier.__main__ import run, verify_git

    from . import study

    source, old = study.verify_sources()
    commit = verify_git(slot, source)
    tests = run(slot, stage, dict(kind="tests"))
    material = run(slot, stage, dict(kind="overlap"))
    persist(stage / "overlap.json", material)
    print("Input lock", material["input_sha256"], "schedule", material["schedule_sha256"], flush=True)
    base = run(slot, stage, dict(kind="controls"))
    compiled = run(slot, stage, dict(kind="compile"))
    variant = run(slot, stage, dict(kind="variant", arm="candidate", thresholds=study.THRESHOLDS))
    study.verify_artifacts(base, compiled, variant, old)
    accuracy = run(slot, stage, dict(kind="accuracy"))
    if not accuracy["passed"] or accuracy["tested_fallback_width"] != min(study.THRESHOLDS.values()):
        raise ValueError("The frozen native operator or direct fallback failed before speech evaluation")
    short = [row for row in accuracy["rows"] if row["length"] < study.THRESHOLDS[str(row["dilation"])]]
    manifest = dict(
        source_sha256=source, source_commit=commit, protocol_sha256=study.PIN, tests=tests, material=material,
        versions=old["versions"], run="held", split="reserved", promotion=False, retuned=False,
        weight_preparation=old["weight_preparation"], original=base, compiled=compiled, variant=variant,
        operator_accuracy={k: v for k, v in accuracy.items() if k != "rows"} | dict(
            direct_cases=len(short), direct_exact=sum(r["routed_exact"] for r in short), sha256=checksum(accuracy),
            material="prior_operator_cases_repeated_separately_outside_speech_denominators",
        ),
    )
    persist(stage / "accuracy.json", accuracy)
    persist(stage / "manifest.json", manifest)
    print("Controls and native checks passed", accuracy["cases"], "cases", len(short), "direct", flush=True)
    return manifest


def panel(slot, stage, manifest):
    from scripts.synthesis_fast.study import checksum, persist
    from scripts.synthesis_fourier.__main__ import run, utc

    from .study import THRESHOLDS, jobs, seal

    folder = stage / "panel"
    folder.mkdir()
    identity = dict(sha256=checksum(manifest), thresholds=THRESHOLDS)
    requests = list(jobs())
    for index, (name, request) in enumerate(requests, 1):
        run(slot, folder, request | dict(identity=identity), name)
        if index % 24 == 0 or index == len(requests):
            print("Panel", index, "/", len(requests), "elapsed", round((utc() - slot.started).total_seconds(), 1), flush=True)
    locked = seal(folder, identity, slot.check)
    persist(stage / "locked.json", locked)
    print("Sealed all trials and archives", locked["jobs_sha256"], locked["archives_sha256"], flush=True)
    scored = run(slot, stage, dict(kind="score", identity=identity, seal=locked, material=manifest["material"],
                                   accuracy_passed=manifest["operator_accuracy"]["passed"]))
    if seal(folder, identity, slot.check) != locked:
        raise ValueError("The sealed panel changed during readout")
    return scored | dict(locked=locked)


def evaluate(work, start, end):
    from scripts.synthesis_fast.__main__ import terminate
    from scripts.synthesis_fast.bundle import digest
    from scripts.synthesis_fast.study import persist
    from scripts.synthesis_fourier.guard import Guard

    class Slot(Guard):
        def supervise(self, request):
            if not self.ready:
                raise RuntimeError("Preflight is required")
            kind = json.loads(request.read_text())["kind"]
            self.command(kind, [sys.executable, "-B", "-m", "scripts.synthesis_fourier_holdout",
                                "worker", "--job", str(request)], env=self.env)

    result = RESULTS / "held.json"
    if (work.is_relative_to(ROOT) or not work.is_dir() or work.stat().st_uid != os.getuid()
            or work.stat().st_mode & 0o077 or any(work.iterdir()) or result.exists()):
        raise SystemExit("Use a fresh, empty private scratch directory outside the checkout before the first result")
    signal.signal(signal.SIGTERM, terminate)
    os.setpriority(os.PRIO_PROCESS, 0, max(10, os.getpriority(os.PRIO_PROCESS, 0)))
    print("Scratch", work, flush=True)
    slot = Slot(work, start, end)
    slot.preflight()
    stage = work / "held"
    stage.mkdir()
    manifest = prepare(slot, stage)
    scored = panel(slot, stage, manifest)
    if any(digest(ROOT / name) != expected for name, expected in manifest["source_sha256"].items()):
        raise ValueError("The evaluation sources changed during measurement")
    report = manifest | scored | dict(guard=slot.summary())
    persist(result, report)
    print("Readout", digest(result), report["gates"], flush=True)
    print("Finished", report["guard"]["finish"], "combined peak MiB", slot.peak_rss, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Frozen, single-window full-length Kokoro confirmation")
    parser.add_argument("stage", choices=("held", "worker"))
    parser.add_argument("--work", type=Path)
    parser.add_argument("--job", type=Path)
    args = parser.parse_args()
    start, end = window()
    if args.stage == "worker" and args.job is not None:
        worker(args.job)
    elif args.stage == "held" and args.work is not None:
        evaluate(args.work.resolve(), start, end)
    else:
        parser.error("A private scratch directory or a supervised job request is required")


if __name__ == "__main__":
    main()
