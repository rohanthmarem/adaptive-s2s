import argparse
import fcntl
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

from reasoning_floor_guard import ROOT, environment, preflight, pressure, swap
from reasoning_gap_guard import memory, stamp, utc

DIR = ROOT / "out/reasoning/gap_rearm"
PLAN = ROOT / "experiments/reasoning/gap_rearm_plan.json"
LIMIT = json.loads(PLAN.read_bytes())["guard"]


def snapshot():
    used, state = preflight(
        LIMIT["minimum_available_gb"] * 1e9 / 2**30, LIMIT["minimum_swap_free_mib"]
    )
    if state["pressure"] != LIMIT["pressure"]:
        raise SystemExit(f"Deferred {state}")
    return used, state


def join():
    from collections import Counter, defaultdict

    from reasoning_gap_data import checked, digest, require, write_json
    from reasoning_gap_external_metric import Reference, Span, observe
    from reasoning_gap_rearm_data import decoded, latched

    path = DIR / "livekit_labels.json"
    checked(path, "1a246df7549ef865a66798eb26c1ea7f033ac21f5d9306a153ad40eaf9c6bd96")
    labels = json.loads(path.read_bytes())
    result = defaultdict(Counter)
    changes = []
    for r in decoded(latched()["external"]):
        if r["source"] != "livekit":
            continue
        x = labels.pop(r["key"])
        require(
            x["pcm"] == r["pcm"] and x["duration"] == r["length_us"],
            "Wrong clip alignment",
        )
        ref = Reference(
            "livekit",
            x["cohort"],
            x["duration"],
            tuple(Span(*s) for s in x["holds"]),
            Span(*x["end"]) if x["end"] else None,
        )
        for pad in [False, True]:
            times = {
                k: [
                    t * 32000
                    for _, t in v["endpoints"]
                    if pad or t * 32000 <= ref.duration
                ]
                for k, v in r["controllers"].items()
            }
            o = {k: observe(ref, t, [], pad) for k, t in times.items()}
            for k, b in o.items():
                key = k + ("_pad" if pad else "")
                base = k.split("_")[0] + "_live"
                a = o[base]
                result[key].update(
                    {
                        "rows": 1,
                        "miss": int(b.end and b.delay is None),
                        "lost": int(a.delay is not None and b.delay is None),
                        "early": int(b.before),
                        "cuts": b.false,
                        "clean": int(b.clean),
                    }
                )
                if times[k] != times[base]:
                    changes.append(
                        [r["key"], key, x["end"], a.delay, b.delay, a.before, b.before]
                    )
    require(not labels, "Missing LiveKit predictions")
    output = DIR / "label_join.json"
    write_json(output, {"scores": result, "changes": changes})
    print(digest(output), result["gamma18_fresh"]["lost"], flush=True)


def work(stage):
    if stage == "join":
        return join()
    if stage == "audit":
        import unittest

        from reasoning_gap_recovery import run

        tests = unittest.defaultTestLoader.discover(
            "tests", "test_reasoning_gap_recovery.py"
        )
        status = unittest.TextTestRunner().run(tests)
        if not status.testsRun or not status.wasSuccessful() or status.skipped:
            raise SystemExit("Recovery checks incomplete")
        join()
        return run()
    from reasoning_gap_data import digest, require, write_json
    from reasoning_gap_external_data import inventory, rows
    from reasoning_gap_external_score import livekit_reference

    clips = [c for c in inventory() if c.source == "livekit"]
    labels = rows(["language", "duration", "cohort", "silence_spans"])
    meta = {}
    for clip, label in zip(clips, labels, strict=True):
        ref = livekit_reference(clip, label)
        meta[clip.key] = {
            "pcm": clip.sha256,
            "duration": clip.us,
            "cohort": ref.cohort,
            "holds": [[s.start, s.stop] for s in ref.holds],
            "end": [ref.end.start, ref.end.stop] if ref.end else None,
        }
    require(
        len(meta) == 2288 and sum(x["end"] is not None for x in meta.values()) == 1744,
        "Incomplete metadata",
    )
    path = DIR / "livekit_labels.json"
    write_json(path, meta)
    print("metadata", len(meta), digest(path), flush=True)


def monitor(args):
    initial, first = snapshot()
    time.sleep(LIMIT["stable_seconds"])
    low, ready = snapshot()
    if low > initial or first["swapouts"] != ready["swapouts"]:
        raise SystemExit("Swap unstable")
    if args.until - time.time() < 8:
        raise SystemExit("Insufficient CPU budget")
    info = {
        "stage": args.stage,
        "started_utc": stamp(),
        "min_available_gib": ready["available_gib"],
        "min_swap_free_mib": ready["free_mib"],
        "peak_combined_mib": 0,
        "peak_growth_mib": 0,
        "max_pressure": ready["pressure"],
    }
    started = previous = time.monotonic()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-B",
            *(["-S"] if args.stage != "metadata" else []),
            __file__,
            *sys.argv[1:],
        ],
        stdin=subprocess.DEVNULL,
        env=environment()
        | {
            "GAP_REARM_PARENT": str(os.getpid()),
            "PYTHONPATH": os.pathsep.join([str(ROOT / "scripts"), str(ROOT / "src")]),
        },
    )
    try:
        while proc.poll() is None:
            try:
                rss = memory(os.getpid()) + memory(proc.pid)
            except OSError:
                if proc.poll() is not None:
                    break
                raise
            level, (used, free) = pressure(), swap()
            low = min(low, used)
            info["peak_combined_mib"] = max(info["peak_combined_mib"], rss)
            info["peak_growth_mib"] = max(info["peak_growth_mib"], used - low)
            info["min_swap_free_mib"] = min(info["min_swap_free_mib"], free)
            info["max_pressure"] = max(info["max_pressure"], level)
            if (
                level != LIMIT["pressure"]
                or used > low
                or free < LIMIT["minimum_swap_free_mib"]
                or rss >= LIMIT["max_combined_mib"]
                or time.time() >= args.until
            ):
                raise SystemExit("Pressure, memory or time stop")
            if time.monotonic() - previous >= 0.5:
                _, now = snapshot()
                info["min_available_gib"] = min(
                    info["min_available_gib"], now["available_gib"]
                )
                previous = time.monotonic()
            try:
                proc.wait(timeout=0.03)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)
        info.update(
            elapsed_s=round(time.monotonic() - started, 6),
            finished_utc=stamp(),
            child_peak_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            / 2**20,
            exit=proc.returncode,
        )
        with (DIR / "metadata_runs.jsonl").open("a") as log:
            print(json.dumps(info), file=log)
        print(json.dumps(info), flush=True)
    if proc.returncode or info["child_peak_mib"] >= LIMIT["max_combined_mib"]:
        raise SystemExit("Guarded study incomplete")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("metadata", "join", "audit"))
    parser.add_argument("--start", type=utc, required=True)
    parser.add_argument("--until", type=utc, required=True)
    parser.add_argument("--swap-free", type=int, choices=(700, 800), default=800)
    args = parser.parse_args()
    LIMIT["minimum_swap_free_mib"] = args.swap_free
    if (
        sys.platform != "darwin"
        or (not sys.flags.no_site and not os.getenv("GAP_REARM_PARENT"))
        or Path.cwd() != ROOT
        or not args.start <= time.time() < args.until
    ):
        raise SystemExit("Use local Python -S in an approved window")
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    if os.environ.get("GAP_REARM_PARENT") == str(os.getppid()):
        work(args.stage)
        return
    DIR.mkdir(parents=True, exist_ok=True)
    with (DIR / "serial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monitor(args)


if __name__ == "__main__":
    main()
