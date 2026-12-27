from __future__ import annotations

import fcntl
import os
from collections import Counter
from datetime import UTC, datetime

from reasoning_direct_records import Journal, context
from reasoning_direct_store import (
    ROOT, Study, committed, digest, file_hash, implementation, parse, read, require, save,
)

AUTHORIZATION = "dev_resume_1847"
START = datetime(2026, 12, 27, 18, 47, tzinfo=UTC)
END = datetime(2026, 12, 27, 18, 56, 45, tzinfo=UTC)
INTERRUPTED = {"status": "interrupted", "wall_s": None, "result": None}


def window(phase, now, until):
    require(phase == "dev" and START <= now < until == END, "Outside development continuation")


def first_receipt(journal, rules):
    marker, receipt = journal.paths(0)
    require(journal.context_id == rules["context"] and len(journal.rows) == 96
            and file_hash(marker) == rules["first_marker_sha256"]
            and file_hash(receipt) == rules["first_receipt_sha256"]
            and digest(journal.rows[1:]) == rules["suffix_sha256"], "Changed journal or unsent suffix")


def verify_start(journal, rules):
    first_receipt(journal, rules)
    require(journal.replay() == [INTERRUPTED], "Continuation must start at the first unsent request")


def inputs(study, guard):
    path = study.public(AUTHORIZATION)
    previous = study.public("dev_interrupted")
    for target in (path, previous, ROOT / "scripts/reasoning_direct_resume.py",
                   ROOT / "tests/test_reasoning_direct_resume.py"):
        committed(target)
    rules = read(path)
    earlier = read(previous)
    require(rules["phase"] == "dev" and datetime.fromisoformat(rules["start_utc"]) == START
            and datetime.fromisoformat(rules["end_utc"]) == END and rules["remaining"] == 95
            and rules["guard_sha256"] == guard == earlier["native_log"]["authorization_sha256"]
            and rules["interruption_sha256"] == file_hash(previous)
            and rules["first_receipt_sha256"] == earlier["raw_payload_sha256"]
            and rules["code"] == implementation("native", "records", "headroom", "resume"),
            "Development continuation lock mismatch")
    parents, identity = context(study, "dev")
    require({p: file_hash(study.public(p)) for p in parents} == earlier["parents"],
            "Changed development prompts or prefix lock")
    rows = study.load("dev_plan", ("dev_asr",))
    return Journal(study.root / "dev" / "rows", identity, rows), rules


def continuation(study, phase, until, guard):
    window(phase, datetime.now(UTC), until)
    journal, rules = inputs(study, guard)
    verify_start(journal, rules)
    return file_hash(study.public(AUTHORIZATION))


def projection(journal, history):
    require(history and history[0] == INTERRUPTED and len(history) <= len(journal.rows),
            "Invalid development prefix")
    return [
        {k: row[k] for k in ("index", "key", "clip", "view", "arm", "length")} | receipt
        for row, receipt in zip(journal.rows[:len(history)], history, strict=True)
    ]


def seal_progress(study):
    from reasoning_direct_headroom import verify_inputs

    journal, rules = inputs(study, verify_inputs(study))
    first_receipt(journal, rules)
    authorization = file_hash(study.public(AUTHORIZATION))
    with (study.root / "native_runs.jsonl").open() as stream:
        records = [parse(line) for line in stream]
    runs = [r for r in records if r.get("authorization_sha256") == authorization]
    require(runs and all(r["context"] == journal.context_id and r["phase"] == "dev"
                         and all(child["returncode"] is not None for child in r["children"]) for r in runs),
            "Need a terminated continuation")
    history = journal.replay(recover=True)
    outputs = projection(journal, history)
    complete = len(history) == len(journal.rows)
    require(complete == runs[-1]["ok"], "Inconsistent run progress")
    if complete:
        save(study.local("dev_predictions"), outputs)
    aggregate = {
        "ended_utc": runs[-1]["end"], "context": journal.context_id, "authorization_sha256": authorization,
        "status": Counter(row["status"] for row in history), "attempts": len(history),
        "unsent": len(journal.rows) - len(history), "predictions_sha256": digest(outputs),
        "activation_computed": False, "complete": complete, "run_sha256": digest(runs),
        "runs": [{k: v for k, v in run.items() if k != "children"} |
                 {"reaped": len(run["children"])} for run in runs],
    }
    name = "dev_receipts" if complete else AUTHORIZATION + "_stop"
    save(study.public(name), aggregate)
    print({k: v for k, v in aggregate.items() if k != "runs"})


if __name__ == "__main__":
    os.umask(0o077)
    study = Study()
    with (study.root / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seal_progress(study)
