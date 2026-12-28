from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

from .study import DESIGN, END, PROPOSAL, ROOT, START, TEST, WORK, checksum, digest, jobs, persist, seal, sources

MODULE = "scripts.synthesis_fourier_groups"


def utc():
    return datetime.now(timezone.utc)


def worker(request):
    if os.environ.get("FOURIER_PARENT") != str(os.getppid()) or not START <= utc() < END:
        raise SystemExit("An active supervised CPU window is required")
    if not request.is_relative_to(WORK) or request.name != "job.json":
        raise SystemExit("Unexpected pilot request")
    job = json.loads(request.read_text())
    kind = job["kind"]
    if kind == "tests":
        suite = unittest.defaultTestLoader.discover(str(TEST.parent), pattern=TEST.name)
        outcome = unittest.TextTestRunner(verbosity=1).run(suite)
        if outcome.skipped or not outcome.wasSuccessful() or not outcome.testsRun:
            raise SystemExit("Pilot checks failed")
        record = dict(passed=outcome.testsRun)
    elif kind == "build":
        from .graph import build

        record = build(request.parent)
    else:
        manifest = json.loads((WORK / "manifest.json").read_text())
        if checksum(manifest) != job["identity"]:
            raise ValueError("Pilot identity changed")
        if kind == "score":
            from .score import score

            record = score(WORK / "panel", job["locked"])
        elif kind in ("timing", "trace"):
            from .render import block

            record = block(WORK, manifest["build"], job)
        elif kind in ("interrupt", "inflight"):
            from .interrupt import run

            record = run(WORK, manifest["build"], job)
        else:
            raise ValueError("Unexpected pilot step")
    persist(request.parent / "record.json", record)


def reserve(slot, path, job):
    slot.check(launch=True)
    path.mkdir(mode=0o700)
    request = path / "job.json"
    persist(request, job)
    try:
        slot.command(job["kind"], [sys.executable, "-B", "-m", MODULE, "worker", "--job", str(request)], env=slot.env)
        if digest(request) != checksum(job):
            raise ValueError("Reservation changed")
        return json.loads((path / "record.json").read_text())
    except BaseException as error:
        persist(path / "failure.json", dict(when=utc().isoformat(), error=str(error), retries=0))
        raise


def committed(slot, code):
    def git(*args):
        return slot.command("git", ["git", *args], capture=True).strip()

    git("ls-files", "--error-unmatch", "--", *code)
    if git("diff", "--name-only", "HEAD", "--", *code):
        raise ValueError("Uncommitted experiment inputs")
    relative = str(DESIGN.relative_to(ROOT))
    if git("rev-parse", f"1a9feac:{relative}") != git("rev-parse", "HEAD:" + relative):
        raise ValueError("The approved design changed")
    return git("log", "-1", "--format=%H", "--", *code)


def limits(previous):
    approved = PROPOSAL["guard"]
    result = dict(previous, preflight_s=10)
    fields = dict(combined_cap_mib=approved["process_tree_cap_mib"], pressure=approved["pressure"],
                  launch_available_gib=approved["launch_min_gib"], running_available_gib=approved["run_min_gib"],
                  launch_file_backed_gib=approved["launch_file_backed_min_gib"],
                  launch_swap_free_mib=approved["swap_free_min_mib_launch_run"][0],
                  running_swap_free_mib=approved["swap_free_min_mib_launch_run"][1],
                  swap_growth_mib=approved["swap_growth_mib"], swapouts=approved["swapouts"],
                  sample_s=approved["poll_s"], parallel_workers=1, network_assets=False,
                  ort_threads=4, blas_threads=1, spin=False, provider="CPUExecutionProvider")
    if any(result.get(key) != value for key, value in fields.items()):
        raise ValueError("Changed pilot guard")
    return result


def pilot():
    from scripts.synthesis_fourier import guard

    guard.LIMITS = limits(guard.LIMITS)
    if not START <= utc() < END or WORK.resolve() != WORK:
        raise SystemExit("The assigned slot and fresh local work directory are required")
    WORK.mkdir(mode=0o700, exist_ok=False)
    os.setpriority(os.PRIO_PROCESS, 0, max(10, os.getpriority(os.PRIO_PROCESS, 0)))
    slot = guard.Guard(WORK, START, END)
    slot.env.pop("INKLING_KOKORO_CPU", None)
    slot.env.update(PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", S2S_GROUP_POOLED="0", S2S_GROUP_TRACE="0", S2S_GROUP_OBSERVE="0")
    slot.preflight()
    code = sources()
    commit = committed(slot, code)
    manifest = dict(source_commit=commit, source_sha256=code, design="1a9feac", phase="pilot",
                    schedule=list(jobs()), promotion=False, held_access=False)
    for kind in ("tests", "build"):
        manifest[kind] = reserve(slot, WORK / kind, dict(kind=kind))
    identity = checksum(manifest)
    persist(WORK / "manifest.json", manifest)
    panel = WORK / "panel"
    panel.mkdir(mode=0o700)
    for name, job in jobs():
        reserve(slot, panel / name, job | dict(identity=identity))
        print("Completed", name, utc().isoformat(), flush=True)
    lock = seal(panel, identity)
    persist(WORK / "lock.json", lock)
    print("Locked", lock, flush=True)
    result = reserve(slot, WORK / "score", dict(kind="score", identity=identity, locked=lock))
    if sources() != code or seal(panel, identity) != lock or digest(WORK / "manifest.json") != identity:
        raise ValueError("Inputs or output records changed")
    result["gates"]["guard"] = True
    result.update(guard=slot.summary(), passed=all(result["gates"].values()))
    persist(WORK / "result.json", result | manifest | dict(locked=lock))
    print("Pilot", result["gates"], "peak MiB", result["guard"]["sampled_peak_rss_mib"], utc().isoformat(), flush=True)


def terminate(signum, frame):
    raise SystemExit("Pilot interrupted")


def main():
    parser = argparse.ArgumentParser(description="Guarded CPU pilot for parallel Fourier convolutions")
    parser.add_argument("action", choices=("pilot", "worker"))
    parser.add_argument("--job", type=Path)
    args = parser.parse_args()
    if args.action == "worker" and args.job is not None:
        worker(args.job.resolve())
    elif args.action == "pilot" and args.job is None:
        if WORK.exists() or WORK.is_symlink():
            parser.error("A reservation already exists. Keep all prior records.")
        signal.signal(signal.SIGTERM, terminate)
        try:
            pilot()
        except BaseException as error:
            if WORK.is_dir() and not (WORK / "halt.json").exists() and not isinstance(error, FileExistsError):
                persist(WORK / "halt.json", dict(at=utc().isoformat(), error=str(error), retries=0))
            raise
    else:
        parser.error("Invalid pilot arguments")


if __name__ == "__main__":
    main()
