from __future__ import annotations

import fcntl
import os
import signal
from pathlib import Path

from spoken_reasoning import digest, write_json

from . import study as s

NOTE = s.ROOT / "continuation.json"


def resume():
    s.authorize()
    previous = s.panel.read(s.FAILURE)
    cases = s.d.cases()
    done = [s.d.path(*pair) for pair in cases[:2]]
    if (
        NOTE.exists()
        or s.d.RESULT.exists()
        or previous["replication"] != digest(s.SEAL)
        or previous["reason"] != "Insufficient file-backed launch headroom"
        or previous["completed"] != list(map(str, done))
        or set((s.ROOT / "batches").iterdir()) != set(done)
    ):
        raise SystemExit("Only untouched workers may start after the between-worker refusal")
    for path, pair in zip(done, cases, strict=False):
        s.report.validate(s.panel.read(path), *pair)
    guard = s.Guard()
    guard.start()
    old = previous["observations"]
    if guard.baseline != old["swapouts"] or guard.baseline != old["initial_swapouts"]:
        raise SystemExit("Swapouts after pause")
    guard.samples += old["samples"]
    note = {
        "reason": "resume_unstarted_workers_after_between_worker_memory_refusal",
        "original": digest(s.SEAL),
        "refusal": digest(s.FAILURE),
        "prior": {str(p): digest(p) for p in done},
        "runner": digest(Path(__file__)),
        "resume_preflight": guard.record(),
        "remaining": cases[2:],
    }
    s.panel.freeze(NOTE, note)
    print(s.encode(note), flush=True)
    try:
        for block, arm in cases[2:]:
            s.batch(block, arm, guard)
    except BaseException as exc:
        write_json(s.ROOT / "continuation_stop.json", {
            "reason": str(exc), "resource": guard.record(), "start": digest(NOTE)
        })
        raise
    s.panel.freeze(s.d.RESULT, s.collect())
    s.verify()


if __name__ == "__main__":
    os.setpriority(os.PRIO_PROCESS, 0, s.initial.LIMITS["nice"])
    signal.signal(signal.SIGTERM, s.study.stop)
    with s.panel.SEAL.open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if s.registration() != s.panel.read(s.SEAL):
            raise ValueError("Changed registration")
        with s.replication():
            resume()
