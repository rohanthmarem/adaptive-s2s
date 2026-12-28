from __future__ import annotations

import json
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]

from scripts.reasoning_direct_store import file_hash, read, require, save, timestamp
from scripts.reasoning_first_data import PIN, PRIVATE, clock_join, histories, plan, records
from scripts.reasoning_multicat_stage import Monitor, Stop

WINDOWS = ROOT / "experiments/reasoning/first_action/windows.json"
SUITE = "18918101064ae1a672af2f37828eb58e56a255d07a9399b612e1d2a75224f096"


def inventory():
    sys.path.append(str(ROOT / ".venv/lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"))
    from scripts.reasoning_first_fit import examples, split

    rows = records("train")
    prior = histories("train", rows)
    folds = []
    for fold in plan()["intervention"]["folds"]:
        train, calibration = split(rows, fold["fit"], fold["calibrate"])
        folds.append([len(train), len(calibration)])
    count = ticks = 0
    for key, (raw, hidden) in examples("train", rows):
        require(rows[count]["id"] == key and len(raw) == 4 * len(hidden), "Unpaired blocks")
        count += 1
        ticks += len(hidden)
    require(len(rows) == count == len(prior), "Incomplete examples")
    return dict(rows=count, ticks=ticks, histories=len(prior), fold_counts=folds)


def clock(folder):
    results, order = clock_join("train")
    save(folder / "order.json", order)
    save(folder / "timing.json", results)
    return dict(members=len(results["members"]), ordered=sum(map(len, order)), groups=len(order),
                considered=len(results["outcomes"]), order=file_hash(folder / "order.json"),
                timing=file_hash(folder / "timing.json"))


def main(stage):
    os.umask(0o077)
    start = time.monotonic()
    cfg = read(WINDOWS)
    require(stage in ("inventory", "train_clock") and cfg["protocol"] == PIN, "Unapproved stage")
    first, last = (cfg["day"] + "T" + bound + "Z" for bound in cfg["train_conditional"])
    limits = cfg[stage]
    guard = Monitor(dict(stop_before_utc=last, peak_mib_exclusive=limits["rss_mib"],
                         launch_free_inactive_gib=8.5, live_free_inactive_gib=7, pressure=1))
    require(datetime.fromisoformat(first).timestamp() <= time.time() < guard.stop - 12, "Unavailable slot")
    guard.stop = min(guard.stop, time.time() + limits["wall_s"] - 3)
    folder = PRIVATE / stage
    require(folder.resolve() == folder, "Unsafe path")
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = dict(stage=stage, started=timestamp(), protocol=PIN, guard=guard.log, passed=False)
    try:
        with guard:
            low = guard.low
            since = time.monotonic()
            while time.monotonic() - since < 10:
                signal.pause()
                guard.check(launch=True)
                require(guard.low == low, "Unstable swap")
            report["stable_seconds"] = round(time.monotonic() - since, 3)
            green = read(PRIVATE / "green/receipt.json")
            require(green["passed"] and green["suite"] == SUITE and green["total"] == 18, "Synthetic prerequisite")
            require(file_hash(ROOT / "tests/test_reasoning_first_action.py") == SUITE, "Changed tests")
            require(file_hash(ROOT / "scripts/reasoning_first_guard.py") == plan()["native"]["guard"], "Guard revision")
            if stage == "train_clock":
                previous = read(PRIVATE / "inventory/receipt.json")
                require(previous["passed"] and previous["protocol"] == PIN, "Failed train inventory")
                report["inventory"] = file_hash(PRIVATE / "inventory/receipt.json")
            report["runtime"] = file_hash(Path(__file__))
            report["summary"] = inventory() if stage == "inventory" else clock(folder)
        report["passed"] = True
    except (Stop, Exception) as err:
        report["failure"] = type(err).__name__
        if isinstance(err, Stop):
            report["reason"] = str(err)
        trace, lines = err.__traceback__, []
        while trace:
            name = Path(trace.tb_frame.f_code.co_filename).name
            if name.startswith("reasoning_first_"):
                lines.append([name, trace.tb_lineno])
            trace = trace.tb_next
        report["lines"] = lines
    report.update(ended=timestamp(), elapsed_s=round(time.monotonic() - start, 4))
    save(folder / "receipt.json", report)
    print(json.dumps(report, sort_keys=True))
    return int(not report["passed"])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
