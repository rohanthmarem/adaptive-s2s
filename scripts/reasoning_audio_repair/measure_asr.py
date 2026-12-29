from __future__ import annotations

import argparse
import os
import re
import sys
from contextlib import contextmanager
from time import perf_counter_ns

from . import recognition
from .archive import PREPARED
from .audio_only import read_audio
from .common import PLAN, SOURCE, Rejected, check_id, offline, require, show
from .cost import audio_cost, estimate_remaining
from .pcm import inventory


@contextmanager
def silent_runtime():
    saved = (os.dup(1), os.dup(2))
    try:
        with open(os.devnull, "wb", buffering=0) as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        for original, saved_fd in enumerate(saved, 1):
            os.dup2(saved_fd, original)
            os.close(saved_fd)


def measure(prepared, previous=None):
    start = perf_counter_ns()
    key = check_id(prepared["pin"])
    tasks = read_audio(PREPARED, key)
    stats = inventory(tasks)
    require(len(tasks) == SOURCE["target_rows"] == prepared["tasks"]
            and stats["turns"] == prepared["user_turns"]
            and all(prepared[k] == value for k, value in stats.items()), "asr_inputs")
    pilot = previous is None
    config = PLAN["asr"]
    require(config["device"] == "cpu" and config["threads"] == 1
            and config["compute_type"] == "int8", "asr_backend")
    selected = recognition.keys_for(tasks, pilot)
    timing = recognition.run(key, pilot, previous, fresh=True)
    recognized = recognition.read_asr(tasks, key, timing["pin"], pilot)
    cost = audio_cost(tasks, recognized, pilot)
    elapsed = perf_counter_ns() - start
    require(cost["work"]["unique"] == timing["unique_clips"] and cost["work"]["frames"] == timing["frames"]
            and elapsed >= timing["stage_ns"] >= timing["computed_ns"] + timing["model_load_ns"]
            and timing["model_load_ns"] > 0, "timing")
    result = {**timing, "total_ns": elapsed, "cost": cost}
    if pilot:
        result["forecast"] = estimate_remaining(tasks, selected, recognized["entries"], elapsed,
                                                 timing["model_load_ns"])
    return result


def main():
    from .stages import guard_receipt

    parser = argparse.ArgumentParser()
    parser.add_argument("--preparation-registry", required=True)
    parser.add_argument("--preparation-receipt", required=True)
    args = parser.parse_args()
    offline()
    with silent_runtime():
        receipt = guard_receipt("prepare-history", args.preparation_registry, args.preparation_receipt)
        result = measure(receipt["report"])
    show(result)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        reason = str(error) if isinstance(error, Rejected) else type(error).__name__
        show({"rejected": reason if re.fullmatch("[A-Za-z0-9_]+", reason) else "unclassified"})
        raise SystemExit(1) from None
