from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from datetime import datetime
from pathlib import Path

from scripts.synthesis_fast.__main__ import terminate
from scripts.synthesis_fast.bundle import ROOT, digest
from scripts.synthesis_fast.study import checksum, persist
from scripts.synthesis_fourier.__main__ import verify_git
from scripts.synthesis_fourier.guard import Guard, utc
from scripts.synthesis_fourier_bundle.validate import jobs, seal, sources

PREFIX = 87
MANIFEST = "5bd40ccc3e622a6e9c15c7938b6f5a9521de0a27842c271c2281fd438237f6ce"
HALT = "99958de87081f63b9b7e66dffbd7116d0a9badd7f1b721b133030500b1ac9099"
MODULE = "scripts.synthesis_fourier_bundle.validate"
FIRST = dict(start="2026-12-28T00:00:27.634344+00:00", preflight="2026-12-28T00:00:35.370955+00:00",
             stopped="2026-12-28T00:02:55.953556+00:00", reason="available_at_launch", available_gib=9.352996826171875,
             pressure=1, swap_used_mib=8639.25, swap_free_mib=1600.75, swapouts=45009137, tests_passed=24,
             in_flight=0, source="original_controller_output", complete_peak_summary_available=False)


def check_prefix(work, manifest, tasks):
    panel = work / "panel"
    if digest(work / "manifest.json") != MANIFEST or digest(work / "guard.json") != HALT:
        raise ValueError("Original reservation changed")
    if sources() != manifest["source_sha256"]:
        raise ValueError("The registered implementation changed")
    entries = {}
    for name, job in tasks[:PREFIX]:
        folder = panel / name
        files = ["job.json", "record.json"]
        if job["repeat"] == 0:
            files.extend(f"turn{n}.npz" for n in job["positions"])
        if folder.is_symlink() or set(p.name for p in folder.iterdir()) != set(files):
            raise ValueError(f"Incomplete prior reservation for {name}")
        if digest(folder / "job.json") != checksum(job | dict(identity=MANIFEST)):
            raise ValueError(f"Changed reservation for {name}")
        entries[name] = {n: digest(folder / n) for n in files}
    return checksum(entries)


def verify_assets(work):
    if os.environ.get("FOURIER_PARENT") != str(os.getppid()):
        raise ValueError("A guarded reservation is required")
    from inkling_duplex.synthesis_fourier import (
        MANIFEST as FILE, SPLIT, VOICES, VOICE_HASH, verify_accelerate, verify_asset, verify_primary,
    )
    from scripts.synthesis_fast.bundle import VOICE_PATH
    from scripts.synthesis_margin.plan import STAGES

    bundle = work / "moved package"
    verify_primary(bundle / FILE, bundle / VOICES)
    verify_accelerate(bundle / "accelerate")
    verify_asset(VOICE_PATH, VOICE_HASH)
    verify_asset(STAGES / "utterance.onnx", SPLIT["utterance.onnx"])
    for name in ("vocoder.onnx", "synthesis.dylib"):
        if not (work / "bundles/margin" / name).samefile(bundle / name):
            raise ValueError("The Fourier reference is no longer pinned")


def reserve(slot, directory, job):
    slot.check(launch=True)
    directory.mkdir(mode=0o700)
    request = directory / "job.json"
    persist(request, job)
    program = ["-I", str(ROOT / "scripts/synthesis_fourier_bundle/validate.py")] if job["kind"] == "outside" else [
        "-m", MODULE,
    ]
    try:
        slot.command(job["kind"], [sys.executable, "-B", *program, "worker", "--job", str(request)], env=slot.env)
        if digest(request) != checksum(job) or not (directory / "record.json").is_file():
            raise ValueError("Changed request or missing response")
    except BaseException as exc:
        persist(directory / "failure.json", dict(at=utc().isoformat(), error=str(exc), retry=False))
        raise


def resume(work, start, until):
    if work.is_relative_to(ROOT) or work.stat().st_uid != os.getuid() or work.stat().st_mode & 0o077:
        raise ValueError("Use the original private scratch directory")
    if digest(work / "manifest.json") != MANIFEST or digest(work / "guard.json") != HALT:
        raise ValueError("Unexpected reservation")
    first = json.loads((work / "guard.json").read_text())
    manifest = json.loads((work / "manifest.json").read_text())
    if not first["halted"] or start.isoformat() != first["start"] or until.isoformat() != first["until"]:
        raise ValueError("Expected a single interrupted window")
    tasks = list(jobs())
    panel = work / "panel"
    if {p.name for p in panel.iterdir()} != {name for name, _ in tasks[:PREFIX]}:
        raise ValueError("The existing panel is not the exact scheduled prefix")
    failed = work / "continuation"
    failed_guard = json.loads((failed / "guard.json").read_text())
    if failed_guard != first | dict(halted=False) or (failed / "prefix.json").exists():
        raise ValueError("Unexpected preflight state")
    preflight = dict(start="2026-12-28T00:05:17.814051+00:00", step="colab-pool status",
                     error="PermissionError: [Errno 1] Cannot measure synthesis process",
                     reservations_started=0, guard=failed_guard, source_commit="cb2598c")
    checkpoint = work / "continuation2"
    checkpoint.mkdir(mode=0o700)
    signal.signal(signal.SIGTERM, terminate)
    os.setpriority(os.PRIO_PROCESS, 0, max(10, os.getpriority(os.PRIO_PROCESS, 0)))
    slot = Guard(checkpoint, start, until)
    if slot.initial.swapouts != first["swapouts"] or slot.initial.swap_used_mib > first["low"]:
        raise ValueError("Swap changed between reservations")
    slot.env.pop("INKLING_KOKORO_CPU", None)
    slot.env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    slot.preflight()
    driver = {str(Path(__file__).relative_to(ROOT)): digest(Path(__file__))}
    driver_commit = verify_git(slot, driver)
    if verify_git(slot, manifest["source_sha256"]) != manifest["source_commit"]:
        raise ValueError("Registered source commit changed")
    prefix = check_prefix(work, manifest, tasks)
    if digest(work / "moved package/fourier.json") != manifest["build"]["manifest_sha256"]:
        raise ValueError("Package changed after relocation")
    slot.command("integrity", [sys.executable, "-B", "-m", "scripts.synthesis_fourier_continue",
                              "--verify-assets", "--work", str(work)], env=slot.env)
    split = dict(initial=FIRST, failed_preflight=preflight, original_guard=first, original_guard_sha256=HALT, prefix_sha256=prefix,
                 before=PREFIX, remaining=len(tasks) - PREFIX, last_before=tasks[PREFIX - 1][0], first_after=tasks[PREFIX][0],
                 source_sha256=driver, source_commit=driver_commit, all_pairs_retained=True)
    persist(checkpoint / "prefix.json", split)
    print("Verified prefix", PREFIX, prefix, "continuing at", tasks[PREFIX][0], flush=True)
    for name, job in tasks[PREFIX:]:
        reserve(slot, panel / name, job | dict(identity=MANIFEST))
    lock = seal(panel, MANIFEST)
    if check_prefix(work, manifest, tasks) != prefix:
        raise ValueError("Previously recorded bytes changed")
    persist(work / "locked.json", lock)
    print("Sealed", lock, flush=True)
    reserve(slot, work / "score", dict(kind="score", locked=lock, identity=MANIFEST))
    result = json.loads((work / "score/record.json").read_text())
    if check_prefix(work, manifest, tasks) != prefix or seal(panel, MANIFEST) != lock:
        raise ValueError("The panel changed during scoring")
    persist(work / "result.json", manifest | result | dict(locked=lock, split_run=split, continuation_guard=slot.summary()))
    print("Integration gates", result["gates"], "result", work / "result.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--start", type=datetime.fromisoformat)
    parser.add_argument("--until", type=datetime.fromisoformat)
    parser.add_argument("--verify-assets", action="store_true")
    args = parser.parse_args()
    if args.verify_assets:
        verify_assets(args.work.resolve())
    elif args.start and args.until:
        resume(args.work.resolve(), args.start, args.until)
    else:
        parser.error("Assign the approved reservation")
