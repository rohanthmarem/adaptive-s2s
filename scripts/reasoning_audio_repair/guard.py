import argparse
import hashlib
import json
import os
import resource
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .common import CONFIG, ROOT, WORK, checkpoint, load, now, offline, require, seal, show


STAGES = {
    "check-footer": (100, ["-S", "-m", "unittest", "scripts.reasoning_audio_repair.test_footer"]),
    "footer": (200, ["-m", "scripts.reasoning_audio_repair.footer", "--metadata-only"]),
}


def window(start, stop, cap):
    low, high = (datetime.fromisoformat(value) for value in (start, stop))
    require(low.tzinfo == high.tzinfo == timezone.utc and low < high, "utc_window")
    require(low <= datetime.now(timezone.utc) <= high - timedelta(seconds=10), "outside_slot")
    return {"window_utc": [low.isoformat(), (high - timedelta(seconds=2)).isoformat()],
            "pressure": 1, "minimum_gib": {"launch": 9, "live": 7}, "combined_mib": cap}


def git_blob(path):
    content = path.read_bytes()
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()


def registered(pin, stage):
    registry = CONFIG.with_name("footer_check.json")
    require(git_blob(registry) == pin, "registry_changed")
    record = json.loads(registry.read_bytes())
    for name, expected in record["files"].items():
        path = ROOT / name
        require(path.resolve() == path and path.is_relative_to(ROOT)
                and git_blob(path) == expected, "source_changed")
    if stage == "footer":
        first = load(WORK / "checks" / pin / "check-footer" / "receipt.json", "guard")
        require(first["ok"] and first["stage"] == "check-footer" and first["pin"] == pin, "failed_checks")
    return record["slots"][stage]


def supervise(watch, command, output):
    while time.monotonic() - watch.start < 5:
        watch.check(launch=True)
        time.sleep(0.1)
    watch.check(launch=True)
    require(watch.stop - time.monotonic() > 3, "no_time")
    with output.open("xb") as log:
        child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                 start_new_session=True)
        try:
            while child.poll() is None:
                try:
                    usage = watch.peak(child.pid)
                except OSError:
                    if child.poll() is not None:
                        break
                    raise
                watch.check(child=usage)
                try:
                    child.wait(timeout=0.03)
                except subprocess.TimeoutExpired:
                    pass
            watch.check(child=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
            require(child.returncode == 0, "worker_failure")
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--pin", required=True)
    args = parser.parse_args()
    cap, flags = STAGES[args.stage]
    limits = window(*registered(args.pin, args.stage), cap)
    os.umask(0o077)
    offline()
    sys.path.insert(0, str(ROOT / "scripts"))
    from scripts.reasoning_styletalk_stage import Guard, code

    class SteadyGuard(Guard):
        def check(self, launch=False, child=0):
            super().check(launch, child)
            require(self.low == initial_swap, "swap_changed")

    watch = SteadyGuard({"schema": limits}, args.pin, checkpoint(Path(__file__)))
    initial_swap = watch.low
    folder = WORK / "checks" / args.pin / args.stage
    require(folder.resolve() == folder, "check_directory")
    folder.mkdir(parents=True)
    output = folder / "run.log"
    watch.log.update(stage=args.stage, limits=limits)
    try:
        supervise(watch, [sys.executable, "-B", "-u", *flags], output)
        registered(args.pin, args.stage)
        watch.check()
        watch.log["ok"] = True
    except Exception as error:
        watch.log["stop"] = code(error)
    watch.log["end_utc"] = now()
    if output.exists():
        watch.log["output_sha256"] = checkpoint(output)
        if args.stage == "footer":
            try:
                if output.stat().st_size > 16384:
                    raise ValueError("oversized_report")
                watch.log["report"] = json.loads(output.read_bytes())
                if watch.log["report"].get("rows_read") != 0:
                    watch.log["ok"] = False
            except ValueError:
                watch.log["ok"] = False
        if args.stage == "check-footer" and watch.log["ok"]:
            watch.log["tests"] = 5 if b"Ran 5 tests" in output.read_bytes() else 0
            watch.log["ok"] = watch.log["tests"] == 5
    key = seal(folder / "receipt.json", "guard", watch.log)
    show({"receipt": key, **watch.log})
    return int(not watch.log["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
