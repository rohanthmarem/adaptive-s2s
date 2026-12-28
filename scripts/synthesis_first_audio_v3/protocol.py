from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "experiments/synthesis/first_audio_v3"
DESIGN = RESULTS / "design.json"
PLAN = json.loads(DESIGN.read_bytes())
CASES = PLAN["fixtures"]
SPEC = PLAN["design"]
CONDITIONS = PLAN["arms"]["candidate"]
GUARDS = ROOT / "experiments/synthesis/fourier_groups/design.json"
FOURIER = json.loads(GUARDS.read_bytes())
BUNDLE = ROOT / FOURIER["artifact"]
TEST = ROOT / "tests/test_synthesis_first_audio_v3.py"
START = datetime.fromisoformat("2026-12-28T04:37:00+00:00")
STOP = datetime.fromisoformat("2026-12-28T04:42:20+00:00")
RATE = SPEC["rate"]
BLOCK = SPEC["callback_samples"]
TICK_MS = BLOCK * 1000 / RATE
MODULE = "scripts.synthesis_first_audio_v3"


def encode(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def write(path, obj):
    with path.open("xb") as stream:
        stream.write(encode(obj))


def jobs():
    for index in range(len(CASES)):
        order = "AB" if index % 2 == 0 else "BA"
        for position, cold in enumerate(order):
            yield dict(case=index, cold=cold, warm=position == 1)


def pairs():
    for pair, (order, trim) in enumerate(zip(SPEC["orders_per_fixture"], SPEC["trim_by_pair"], strict=True)):
        for arm in order:
            yield dict(pair=pair, trim=trim, arm=arm)


def source_files():
    paths = [
        DESIGN, GUARDS, TEST, *sorted(HERE.glob("*.py")),
        ROOT / "experiments/synthesis/fourier/protocol.json",
        ROOT / "scripts/synthesis_fourier_bundle/validation.json",
        ROOT / "scripts/synthesis_fourier/guard.py",
        ROOT / "scripts/synthesis_fast/guard.py",
        ROOT / "scripts/synthesis_fast/study.py",
        ROOT / "scripts/synthesis_margin/cases.py",
    ]
    for package, names in (
        ("adaptive_s2s", ("tts", "types", "config", "textutil")),
        ("inkling_duplex", ("speech", "synthesis_fourier", "phrases", "synthesis_head", "live", "handoff", "turns")),
    ):
        paths.extend(ROOT / "src" / package / (name + ".py") for name in names)
    return {str(p.relative_to(ROOT)): fingerprint(p.read_bytes()) for p in paths}
