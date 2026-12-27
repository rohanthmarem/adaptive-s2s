from __future__ import annotations

import argparse
import inspect
import os
from itertools import pairwise
from pathlib import Path

from decode_opening_data import ROOT, lines, read
from decode_wake_clock import PERIOD
from decode_wake_live import REVISION, TARGET, proposed
from decode_wake_study import DEST, FREEZE, PANELS, RAW, analyze, protocol
from decode_word_data import replay_rows
from decode_word_study import sealed
from spoken_reasoning import digest, git_file, sha

from inkling_duplex import handoff, live

REGISTRATION = "a76bbda76592d54d6db7eb35e038ef04461834adfb33c7d50d530589fde1abb4"
QUEUE = "scripts/decode_wake_queue.py"
OWNER = "scripts/decode_wake_live.py"
RECORDS = "04ff7da3a2ef378ee0091d630a3eb3a18b282204"


def recover(registered, installed):
    changed = {TARGET, QUEUE, OWNER}
    original = registered["sources"]
    current = installed["sources"]
    if (
        installed | {"sources": original} != registered
        or set(original) != set(current)
        or {p for p in original if original[p] != current[p]} != changed
    ):
        raise ValueError("Unregistered code, clocks or data")
    old = {p: git_file(REVISION, p) for p in changed}
    if any(sha(data) != original[p] for p, data in old.items()):
        raise ValueError("Wrong pre-integration sources")
    restored = proposed(inspect.getsource(live).split("def wake_on_audio(source):")[0], inverse=True)
    if restored != old[TARGET].decode().split("def main():")[0]:
        raise ValueError("Live callbacks, player or owner changed beyond the verified hook")
    classes = inspect.getsource(handoff).split("MIN_SAMPLES =", 1)[1]
    factory = inspect.getsource(live.wake_on_audio).replace("    from .handoff import FrameInbox, Publications\n\n", "")
    queue = "MIN_SAMPLES =" + classes + "\n\n" + factory.replace("queue.Queue", "Queue")
    if not old[QUEUE].decode().endswith(queue):
        raise ValueError("Notification policy differs from tested queue")
    fixture = (ROOT / OWNER).read_text().split("class Stream:", 1)[1]
    prior = fixture.replace(
        "live.converse if self.offline_candidate else baseline()",
        "candidate() if self.offline_candidate else live.converse",
    )
    if prior != old[OWNER].decode().split("class Stream:", 1)[1]:
        raise ValueError("Live fixture changed beyond the owner selection")
    return {p: current[p] for p in changed}


def outlier(panel):
    ledger = lines(DEST / f"{panel}.jsonl")
    case = max(ledger, key=lambda r: r["observed"]["poll32"]["max_lag_us"])
    path = RAW / REGISTRATION / panel / (case["id"] + ".json")
    if digest(path) != case["raw"]:
        raise ValueError("Changed raw callback timestamps")
    record = read(path)
    lanes = {}
    for name, clocks in record["lanes"].items():
        entry = case["observed"][name]
        lanes[name] = {
            "nominal_period_us": PERIOD[name] * 1000 // 24,
            "peak_callback_lag_us": entry["max_lag_us"],
            "longest_inter_callback_us": round(max(b - a for a, b in pairwise(clocks["callbacks"])) / 1000),
            "peak_mic_lag_us": entry["max_input_lag_us"],
            "delayed_periods": entry["late"],
            "word_callback_us": entry.get("callback_us"),
        }
    a, b = (case["observed"][k] for k in ("poll32", "wake32"))
    return {
        "id": case["id"],
        "raw": case["raw"],
        "lanes": lanes,
        "word_grid_saved_ms": (a["sample"] - b["sample"]) / 24 if "sample" in a else None,
        "word_wall_saved_ms": (a["word_us"] - b["word_us"]) / 1000 if "word_us" in a else None,
        "common_pacer": True,
        "os_cause_identified": False,
        "kept_in_primary": True,
    }


def verify():
    if digest(FREEZE) != REGISTRATION:
        raise ValueError("Registration changed")
    changes = recover(read(FREEZE), protocol())
    probes = {}
    for panel in PANELS:
        result = analyze(replay_rows(panel), panel, RAW / REGISTRATION / panel, REGISTRATION, False)
        if result != sha(git_file(RECORDS, f"experiments/decode/wake/{panel}.json")):
            raise ValueError("Measurements differ from the pre-integration commit")
        probes[panel] = {"result": result, "largest_poll32_lag": outlier(panel)}
    return {
        "frozen": REGISTRATION,
        "original": REVISION,
        "measurements": RECORDS,
        "installed": changes,
        "queue": digest(Path(handoff.__file__)),
        "test": digest(ROOT / "tests/test_decode_wake_optin.py"),
        "check": digest(Path(__file__)),
        "panels": probes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("record", "verify"))
    args = parser.parse_args()
    if os.environ.get("WAKE_GUARD") != str(os.getpid()):
        parser.error("Use decode_wake_guard.py")
    print(sealed(DEST / "integration.json", verify(), args.stage == "record"))
