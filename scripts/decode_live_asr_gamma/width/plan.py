from __future__ import annotations

import os
from datetime import UTC, datetime

from ..pool import plan as inherited
from ..prefix.plan import GUARD, PREFIX, Preflight, exclude, limits, source, verify

ROOT = inherited.ROOT.with_name("width")
OUT = inherited.OUT.with_name("width")
CODE = inherited.CODE.with_name("width")
API = OUT / "api"
PLAN = ROOT / "protocol.json"
SPEC = source.read(PLAN) | {"sources": inherited.SPEC["sources"]}
STAGES = ("build", "first", "second")
SETTING = "ADAPTIVE_ORT_WIDTH"
MODULE = "decode_live_asr_gamma.width.run"
MODES = SPEC["runtime"]["requested"]
TARGETS = SPEC["runtime"]["targets"]
GRAPHS = SPEC["runtime"]["graphs"]
__all__ = ["GUARD", "Preflight", "exclude", "limits", "verify"]


def slot(stage, at=None):
    if stage not in STAGES:
        raise ValueError("Unregistered stage")
    times = SPEC["authority_utc"][stage]
    left, right = map(datetime.fromisoformat, times)
    if (
        left.tzinfo != UTC or right.tzinfo != UTC or not left <= (at or datetime.now(UTC)) < right
        or (right - left).total_seconds() > (300 if stage == "build" else 1020)
    ):
        raise SystemExit("Outside width authorization")
    os.environ[PREFIX + "FROM"], os.environ[PREFIX + "UNTIL"] = times
    return times


def code():
    verify({SPEC["source_protocol"]: SPEC["source_protocol_sha256"]})
    paths = [PLAN, inherited.PLAN]
    for folder in (CODE, inherited.CODE):
        paths.extend(path for path in sorted(folder.iterdir()) if path.suffix in (".py", ".cpp", ".hpp"))
    return inherited.code() | {str(path): source.digest(path) for path in paths}


def schedule(stage):
    if stage == "build":
        return [(-1, "compile")]
    if stage not in STAGES:
        raise ValueError("Unknown pass")
    return [({"AB": -1, "BA": -2}[order], arm) for order, arm in SPEC["design"][stage]]


def ordered(rows, block):
    if block not in (-1, -2):
        raise ValueError("Expected both groups")
    groups = (0, 1) if block == -1 else (1, 0)
    return [r for g in groups for r in rows if r["block"] == g]
