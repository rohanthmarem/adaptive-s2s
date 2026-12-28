from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

from ..prefix import plan as previous
from ..prefix.plan import GUARD, PREFIX, Preflight, exclude, source, verify

ROOT = previous.ROOT.with_name("pool")
OUT = previous.OUT.with_name("pool")
CODE = previous.CODE.with_name("pool")
API = OUT / "api"
PLAN = ROOT / "protocol.json"
SPEC = source.read(PLAN) | {"sources": previous.SPEC["sources"]}
STAGES = ("build", "pilot")
MODULE = "decode_live_asr_gamma.pool.run"
SETTING = "ADAPTIVE_ORT_POOL"
__all__ = ["GUARD", "Preflight", "exclude", "verify"]


def slot(stage, at=None):
    if stage not in STAGES:
        raise ValueError("Unknown ORT pool action")
    times = SPEC["authority_utc"][stage]
    left, right = map(datetime.fromisoformat, times)
    if (
        left.tzinfo != UTC or right.tzinfo != UTC or not left <= (at or datetime.now(UTC)) < right
        or (right - left).total_seconds() > {"build": 300, "pilot": 1080}[stage]
    ):
        raise SystemExit("Outside approved CPU window")
    os.environ[PREFIX + "FROM"], os.environ[PREFIX + "UNTIL"] = times
    return times


def code():
    paths = [
        PLAN, Path(SPEC["inherit"]["sources"]),
        Path("src/inkling_duplex/streaming_asr.py"), Path("src/inkling_duplex/speech.py"),
        Path("src/adaptive_s2s/tick_alignment.py"),
        *(CODE.parent / name for name in (
            "cadence/test_runner.py", "cadence/worker.py", "cadence/analysis.py", "cadence/run.py",
            "cadence_paired/test_paired.py", "cadence_paired/report.py", "cadence_paired/protocol.py",
            "cadence_paired_exploratory.py", "efficient/native.py", "efficient/thread_count.py",
            "zero/resources.py", "zero/worker.py", "zero/session.py", "empty/design.py",
            "efficient/vctk/secondary/limits.py",
        )),
    ]
    for folder in (CODE, previous.CODE):
        paths.extend(path for path in sorted(folder.iterdir()) if path.suffix in (".py", ".cpp", ".hpp"))
    return {str(path): source.digest(path) for path in paths}
