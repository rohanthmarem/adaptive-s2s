from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from scripts import v6_conditioned_act_run as run
from scripts import v6_reasoning_acts_store as store

FROZEN = {
    "fit": "2e65365cb8204e5c547aa2eab50ee4b47cd27492895b1f631ef577466208b112",
    "predict": "0ffe3936faa70f7d964bc7406dc97d9548a2982f23571dfb87804901b5e59883",
}
COLUMNS = {
    "reported_actors": "actors",
    "triplets": "triplets",
    "strict4_groups": "groups",
    "actions": "actions",
}


def translate(plan):
    grading = plan["grading"]
    if grading["mask_fields"] != list(COLUMNS):
        raise ValueError("Unregistered panel layout")
    return plan | {"grading": grading | {"mask_fields": list(COLUMNS.values())}}


def receipts():
    return {k: store.committed(run.receipt(k)) for k in FROZEN}


def verify(actual):
    if actual != FROZEN:
        raise ValueError("The original P60 predictions must stay frozen")


def inputs(stage):
    plan, identity = run.registration()
    binding, records = run.chain("score", identity)
    verify(binding["receipts"])
    marker = {
        "source": store.committed(Path(__file__).resolve()),
        "columns": COLUMNS,
        "initial_attempt": "v6_conditioned_act_run.score_KeyError_reported_actors_before_new_decision_counting",
    }
    binding = binding | {"grading": marker}
    if stage == "replay":
        path = run.receipt("score")
        stamp = store.committed(path)
        scored = json.loads(path.read_bytes())
        if (
            scored["binding"] != binding
            or scored["stage"] != "score"
            or scored["study"] != "P60"
            or scored["promotion"]
            or scored["deployment"]
            or store.sha(path) != stamp
        ):
            raise ValueError("Unverified grading bridge")
        records["score"] = scored
        binding = binding | {"receipts": binding["receipts"] | {"score": stamp}}
    return translate(plan), binding, records


def execute(stage):
    if stage not in ("score", "replay"):
        raise ValueError("Only frozen predictions can be graded")
    if any(os.environ.get(k) != "1" for k in run.THREADS):
        raise ValueError("Use one CPU thread")
    start = perf_counter()
    path = store.local(run.ROOT / run.receipt(stage).name)
    if any(p.exists() or p.is_symlink() for p in (path, run.receipt(stage))):
        raise FileExistsError("Receipt already exists")
    plan, binding, records = inputs(stage)
    report = run.execute(stage, store.local(run.legacy.ROOT), binding, records, plan)
    if inputs(stage) != (plan, binding, records):
        raise ValueError("P60 input drift")
    peak = store.peak_bytes()
    if peak >= 540 * 1024**2:
        raise MemoryError("RSS exceeded")
    payload = {
        **report,
        "binding": binding,
        "stage": stage,
        "study": "P60",
        "status": plan["status"],
        "promotion": False,
        "deployment": False,
        "seconds": perf_counter() - start,
        "peak_rss_bytes": peak,
    }
    raw = (
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    store._atomic(path, lambda handle: handle.write(raw))
    print(stage, store.sha(path), round(payload["seconds"], 3), peak, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["score", "replay"])
    execute(cli.parse_args().stage)
