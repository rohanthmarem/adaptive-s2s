from __future__ import annotations

import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from ..efficient.vctk import source
from ..efficient.vctk.secondary import limits

CODE = Path("scripts/decode_live_asr_gamma/zero")
ROOT = Path("experiments/decode/live_asr/gamma/zero")
PRIVATE = Path("out/decode/live_asr/gamma/zero")
HOME = Path("out/decode/isolated_asr_home_55b601ea")
PROTOCOL = ROOT / "protocol.json"
SCHEDULE = ROOT / "schedule.json"
LOCK = ROOT / "registration.json"
SPEC = source.read(PROTOCOL)
ORDER = ((0, "stock"), (0, "zero"), (1, "zero"), (1, "stock"))
PREFIX = "DECODE_LIVE_ASR_"
RATE = 16000
CHUNK = 512


def no_corpus_access(event, args):
    if event in ("open", "os.listdir", "os.scandir") and args and isinstance(args[0], (str, bytes)):
        text = os.fsdecode(args[0]).casefold().replace("-", "").replace("_", "")
        if "hcrc" in text or "maptask" in text:
            raise PermissionError("Excluded corpus")


def isolate():
    sys.addaudithook(no_corpus_access)


def stamp():
    return datetime.now(UTC).isoformat()


def slot(action, *, at=None):
    schedule = source.read(SCHEDULE)
    start, end = map(datetime.fromisoformat, schedule[action])
    now = at or datetime.now(UTC)
    if (
        start.tzinfo != UTC or end.tzinfo != UTC or not start <= now < end
        or (end - start).total_seconds() > SPEC["slot_max_s"][action]
    ):
        raise SystemExit("Outside separately authorized slot")
    os.environ[PREFIX + "FROM"] = start.isoformat()
    os.environ[PREFIX + "UNTIL"] = end.isoformat()
    return [start.isoformat(), end.isoformat()]


def inputs():
    files = [
        PROTOCOL, SCHEDULE, source.PLAN, limits.PLAN,
        ROOT.parent / "empty/protocol.json", ROOT.parent / "empty/commands/prepare.json",
        ROOT.parent / "empty/audit.json", ROOT.parent / "efficient/protocol.json",
        ROOT.parent.parent / "assets.json", ROOT.parent.parent / "protocol.json",
        *sorted(CODE.glob("*.py")),
    ]
    for base, names in (
        ("scripts", (
            "decode_live_asr_assets", "decode_live_asr_metrics", "decode_live_asr_models",
            "decode_live_asr_panel", "decode_live_asr_study", "decode_note_process_study",
            "decode_word_note_align", "spoken_reasoning", "guard_spoken_reasoning",
            "synthesis_focus_slot", "synthesis_focus_guard", "v6_note_alignment", "v6_live",
        )),
        ("scripts/decode_live_asr_gamma", (
            "pipeline", "efficient/thread_count", "efficient/native", "efficient/vctk/source", "empty/analysis",
            "efficient/vctk/secondary/limits", "empty/design", "empty/sources", "empty/prepare",
        )),
        ("src/inkling_duplex", ("live", "speech", "streaming_asr", "turn_capture", "turns")),
        ("src/adaptive_s2s", ("affect_runtime", "word_focus", "asr", "tick_alignment", "delivery_words")),
    ):
        files.extend(Path(base) / (item + ".py") for item in names)
    return {str(p): source.digest(p) for p in files}


def register():
    schedule = source.read(SCHEDULE)
    ready = datetime.now(UTC)
    previous = ready
    for key in ("prepare", "paired"):
        start, stop = map(datetime.fromisoformat, schedule[key])
        if (
            start.tzinfo != UTC or stop.tzinfo != UTC or not previous <= start < stop
            or (stop - start).total_seconds() > SPEC["slot_max_s"][key]
        ):
            raise ValueError("Invalid or overlapping schedule")
        previous = stop
    if PRIVATE.exists():
        raise FileExistsError("Registration must precede setup")
    source.freeze(LOCK, {
        "utc": ready.isoformat(), "files": inputs(), "order": ORDER, "limits": limits.GUARD,
        "authorization": schedule,
    })


def verify():
    data = source.read(LOCK)
    if (
        data["files"] != inputs() or data["limits"] != limits.GUARD
        or data["order"] != [list(row) for row in ORDER] or data["authorization"] != source.read(SCHEDULE)
        or datetime.fromisoformat(data["utc"]) >= datetime.fromisoformat(data["authorization"]["prepare"][0])
    ):
        raise ValueError("Changed registration")
    return source.digest(LOCK)
