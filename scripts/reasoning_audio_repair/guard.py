import argparse
import os
import resource
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .common import CONFIG, ROOT, WORK, checkpoint, now, offline, require, seal, show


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
    parser.add_argument("--start", required=True)
    parser.add_argument("--stop", required=True)
    args = parser.parse_args()
    cap, flags = STAGES[args.stage]
    limits = window(args.start, args.stop, cap)
    os.umask(0o077)
    offline()
    sys.path.insert(0, str(ROOT / "scripts"))
    from scripts.reasoning_styletalk_stage import Guard, code

    watch = Guard({"schema": limits}, checkpoint(CONFIG), checkpoint(Path(__file__)))
    folder = WORK / "checks" / args.stage / now()
    require(folder.resolve() == folder, "check_directory")
    folder.mkdir(parents=True)
    output = folder / "run.log"
    watch.log.update(stage=args.stage, limits=limits)
    try:
        supervise(watch, [sys.executable, "-B", "-u", *flags], output)
        watch.log["ok"] = True
    except Exception as error:
        watch.log["stop"] = code(error)
    watch.log["end_utc"] = now()
    if output.exists():
        watch.log["output_sha256"] = checkpoint(output)
    key = seal(folder / "receipt.json", "guard", watch.log)
    show({"receipt": key, **watch.log})
    return int(not watch.log["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
