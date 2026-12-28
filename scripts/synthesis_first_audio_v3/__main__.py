from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from .protocol import (
    DESIGN, FOURIER, MODULE, PLAN, RESULTS, ROOT, START, STOP, TEST,
    encode, fingerprint, jobs, source_files, write,
)

RECORDS = RESULTS / "records.jsonl"
RECEIPT = RESULTS / "result.json"
HALT = RESULTS / "halt.json"


def utc():
    return datetime.now(timezone.utc)


def interrupted(signum, frame):
    raise SystemExit("Interrupted")


def safety(existing):
    agreed = FOURIER["guard"]
    wanted = dict(
        combined_cap_mib=agreed["process_tree_cap_mib"], pressure=agreed["pressure"],
        launch_available_gib=agreed["launch_min_gib"], running_available_gib=agreed["run_min_gib"],
        launch_file_backed_gib=agreed["launch_file_backed_min_gib"],
        launch_swap_free_mib=agreed["swap_free_min_mib_launch_run"][0],
        running_swap_free_mib=agreed["swap_free_min_mib_launch_run"][1],
        swap_growth_mib=agreed["swap_growth_mib"], swapouts=agreed["swapouts"],
        parallel_workers=1, network_assets=False, spin=False, provider="CPUExecutionProvider",
        sample_s=agreed["poll_s"], ort_threads=4, blas_threads=1, explicit_window_required=True,
    )
    if any(existing.get(k) != v for k, v in wanted.items()):
        raise ValueError("Changed guard")
    return dict(existing, preflight_s=max(existing["preflight_s"], 10))


def worker(folder):
    if os.environ.get("FOURIER_PARENT") != str(os.getppid()) or not START <= utc() < STOP:
        raise SystemExit("Supervised worker and active CPU window required")
    if folder.parent != RESULTS or not folder.name.startswith(".run-"):
        raise ValueError("Unrecognized work path")
    request = json.loads((folder / "request.json").read_bytes())
    if request["code"] != source_files():
        raise RuntimeError("Worker source lock mismatch")
    if request["kind"] == "checks":
        from .faults import run
        from .score import coverage

        suite = unittest.defaultTestLoader.discover(str(TEST.parent), pattern=TEST.name)
        check = unittest.TextTestRunner(verbosity=1).run(suite)
        if not check.wasSuccessful() or check.skipped or not check.testsRun:
            raise RuntimeError("Synthetic checks failed")
        result = dict(passed=check.testsRun, faults=run(), coverage=coverage())
    elif request["kind"] == "timing" and request["job"] in list(jobs()):
        from .measure import run

        result = run(request["job"])
    else:
        raise ValueError("Unexpected reservation")
    write(folder / "response.json", result)


def invoke(slot, folder, request):
    entry = folder / "request.json"
    response = folder / "response.json"
    write(entry, request)
    slot.command(request["kind"], [sys.executable, "-B", "-m", MODULE, "worker", str(folder)], env=slot.env)
    if entry.read_bytes() != encode(request):
        raise ValueError("Request changed")
    data = json.loads(response.read_bytes())
    response.unlink()
    entry.unlink()
    return data


def lock(slot):
    def git(*args):
        return slot.command("git", ["git", *args], capture=True).strip()

    code = source_files()
    git("ls-files", "--error-unmatch", "--", *code)
    if git("diff", "--name-only", "HEAD", "--", *code):
        raise RuntimeError("Uncommitted inputs")
    name = str(DESIGN.relative_to(ROOT))
    if git("rev-parse", "ba6a18b:" + name) != git("rev-parse", "HEAD:" + name):
        raise ValueError("Original design changed")
    return dict(commit=git("log", "-1", "--format=%H", "--", *code), code=code,
                schedule=list(jobs()), design="ba6a18b", retries=0)


def run(folder):
    from scripts.synthesis_fourier import guard
    from .score import score

    guard.LIMITS = safety(guard.LIMITS)
    os.setpriority(os.PRIO_PROCESS, 0, max(10, os.getpriority(os.PRIO_PROCESS, 0)))
    slot = guard.Guard(folder, START, STOP)
    slot.env.pop("INKLING_KOKORO_CPU", None)
    slot.env.update(PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", HF_HOME=str(folder / "home"), S2S_GROUP_POOLED="0")
    slot.preflight()
    manifest = lock(slot)
    checks = invoke(slot, folder, dict(kind="checks", code=manifest["code"]))
    manifest.update(checks=checks["passed"], coverage=checks["coverage"])
    identity = fingerprint(encode(manifest))
    print("Input lock", manifest["commit"], identity, utc().isoformat(), flush=True)
    if (STOP - utc()).total_seconds() < PLAN["future_budget"]["estimated_window_s"]:
        raise SystemExit("Insufficient remaining time for frozen panel")
    blocks = []
    with RECORDS.open("xb") as stream:
        stream.write(encode(dict(manifest=manifest, identity=identity)))
        for job in jobs():
            slot.check(launch=True)
            block = invoke(slot, folder, dict(kind="timing", code=manifest["code"], job=job, identity=identity))
            block["resources"] = slot.history[-1]
            stream.write(encode(block))
            stream.flush()
            blocks.append(block)
            print("Reserved block", len(blocks), utc().isoformat(), flush=True)
    sealed = RECORDS.read_bytes()
    if [json.loads(line) for line in sealed.splitlines()] != [dict(manifest=manifest, identity=identity), *blocks]:
        raise ValueError("Incomplete ledger")
    if manifest["code"] != source_files():
        raise RuntimeError("Code changed during measurement")
    summary = score(blocks, checks["faults"])
    summary.update(inputs=identity, records_sha256=fingerprint(sealed), commit=manifest["commit"], guard=slot.summary(),
                   coverage=checks["coverage"], synthetic_checks=checks["passed"], held_access=False)
    with RECEIPT.open("x", encoding="utf-8") as output:
        json.dump(summary, output, sort_keys=True, indent=2, allow_nan=False)
        output.write("\n")
    print("Closed", summary["gates"], summary["guard"]["sampled_peak_rss_mib"], utc().isoformat(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("pilot", "worker"))
    parser.add_argument("folder", type=Path, nargs="?")
    args = parser.parse_args()
    if args.task == "worker" and args.folder is not None:
        return worker(args.folder.resolve())
    if args.task != "pilot" or args.folder is not None:
        parser.error("Unexpected arguments")
    if not START <= utc() < STOP or RESULTS.resolve() != RESULTS:
        parser.error("Assigned CPU window required")
    if any(f.exists() or f.is_symlink() for f in (RECORDS, RECEIPT, HALT)):
        parser.error("Reservation already used")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        with tempfile.TemporaryDirectory(prefix=".run-", dir=RESULTS) as path:
            run(Path(path))
    except BaseException as exc:
        write(HALT, dict(when=utc().isoformat(), error=type(exc).__name__, reason=str(exc), retries=0))
        raise


if __name__ == "__main__":
    main()
