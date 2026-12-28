from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

from ..cadence_paired.protocol import exclude
from ..cadence_paired_exploratory import GUARD, Preflight
from ..zero.plan import HOME, PREFIX, limits, source, stamp

ROOT = Path("experiments/decode/live_asr/gamma/prefix")
OUT = Path("out/decode/live_asr/gamma/prefix")
CODE = Path("scripts/decode_live_asr_gamma/prefix")
API = OUT / "api"
PLAN = ROOT / "protocol.json"
SPEC = source.read(PLAN)
STAGES = ("build", "pilot", "paired")
MODULE = "decode_live_asr_gamma.prefix.run"


def slot(stage, at=None):
    if stage not in STAGES:
        raise ValueError("Unknown prefix action")
    if stage == "build":
        times = SPEC["tests_build"]["approved_utc"]
    else:
        grant = source.read(ROOT / (stage + ".slot.json"))
        if grant["stage"] != stage or grant["protocol"] != source.digest(PLAN):
            raise SystemExit("Changed authorization")
        times = grant["approved_utc"]
    left, right = map(datetime.fromisoformat, times)
    if (
        left.tzinfo != UTC or right.tzinfo != UTC or not left <= (at or datetime.now(UTC)) < right
        or (right - left).total_seconds() > {"build": 420, "pilot": 1020, "paired": 780}[stage]
    ):
        raise SystemExit("Outside reserved CPU slot")
    os.environ[PREFIX + "FROM"], os.environ[PREFIX + "UNTIL"] = times
    return times


def code():
    return {
        str(path): source.digest(path)
        for path in (PLAN, *(p for p in sorted(CODE.iterdir()) if p.suffix in (".py", ".cpp", ".hpp")))
    }


def verify(files):
    for name, digest in files.items():
        if source.digest(Path(name)) != digest:
            raise ValueError("Changed study dependency " + name)
