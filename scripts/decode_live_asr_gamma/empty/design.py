from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

from ..efficient.vctk import source
from ..efficient.vctk.secondary import limits

ROOT = Path("experiments/decode/live_asr/gamma/empty")
PRIVATE = Path("out/decode/live_asr/gamma/empty")
PROTOCOL = ROOT / "protocol.json"
REGISTRATION = ROOT / "registration.json"
SPEC = source.read(PROTOCOL)
RATE = 16000
TAIL = 2560
KEY = "DECODE_LIVE_ASR_"
ACTIONS = ("prepare", "native", "fallback")
COHORTS = ("slurp", "commands")
ORDER = ((0, "stock"), (0, "repair"), (1, "repair"), (1, "stock"))


def slot(action, cohort):
    if action not in ACTIONS or cohort not in COHORTS:
        raise ValueError("Unknown study action")
    start, end = [datetime.fromisoformat(os.environ[KEY + k]) for k in ("FROM", "UNTIL")]
    if start.tzinfo != UTC or end.tzinfo != UTC or not start <= datetime.now(UTC) < end:
        raise SystemExit("Outside authorized UTC interval")
    if action == "fallback":
        if (
            os.environ.get(KEY + "FALLBACK_AUTHORIZED") != cohort
            or start < datetime.fromisoformat(SPEC["fallback_earliest"])
            or (end - start).total_seconds() > SPEC["fallback_max_s"][cohort]
        ):
            raise SystemExit("Missing separate post-fallback clearance")
    elif [start.isoformat(), end.isoformat()] != SPEC["slots"][cohort][action]:
        raise SystemExit("Changed approved slot")
    return [start.isoformat(), end.isoformat()]


def dependencies():
    script = Path("scripts/decode_live_asr_gamma")
    src = Path("src/inkling_duplex")
    paths = [
        PROTOCOL, ROOT / "origin.json", limits.PLAN, source.PLAN,
        ROOT.parent / "efficient/sources.json", ROOT.parent / "efficient/protocol.json",
        ROOT.parent / "efficient/vctk/secondary/secondary.json",
        ROOT.parent / "recovery/implementation.json", ROOT.parent / "exposure.json",
        ROOT.parent.parent / "inputs.json", ROOT.parent.parent / "assets.json",
        ROOT.parent.parent / "protocol.json", ROOT.parent / "cpu/protocol.json",
        ROOT.parent / "recovery/protocol.json", ROOT.parent / "protocol.json",
        *sorted((script / "empty").glob("*.py")),
        *sorted((script / "efficient").glob("*.py")),
        *sorted((script / "cpu").glob("*.py")),
        *sorted((script / "cpu/guarded").glob("*.py")),
        *[script / path for path in (
            "efficient/vctk/source.py", "efficient/vctk/secondary/limits.py", "pipeline.py",
            "diagnostics.py", "observe.py", "recovery/policy.py",
        )],
        *[src / name for name in ("streaming_asr.py", "live.py", "turn_capture.py", "speech.py")],
        *sorted(Path("scripts").glob("decode_live_asr*.py")),
        *[Path("scripts") / name for name in (
            "v6_live.py", "decode_word_note_align.py", "v6_note_alignment.py", "guard_spoken_reasoning.py",
            "spoken_reasoning.py", "decode_note_process_study.py", "synthesis_focus_slot.py",
        )],
        *[Path("src/adaptive_s2s") / name for name in (
            "tick_alignment.py", "affect_runtime.py", "asr.py", "word_focus.py", "delivery_words.py",
        )],
    ]
    return {str(path): source.digest(path) for path in paths}


def register():
    earliest = min(datetime.fromisoformat(v["prepare"][0]) for v in SPEC["slots"].values())
    if datetime.now(UTC) >= earliest or any((PRIVATE / c).exists() for c in COHORTS):
        raise SystemExit("Registration must precede preparation")
    source.freeze(REGISTRATION, {
        "utc": datetime.now(UTC).isoformat(), "sha256": dependencies(),
        "guard": limits.GUARD, "order": ORDER,
    })


def check():
    fixed = source.read(REGISTRATION)
    if (
        fixed["sha256"] != dependencies() or fixed["guard"] != limits.GUARD
        or [tuple(i) for i in fixed["order"]] != list(ORDER)
        or datetime.fromisoformat(fixed["utc"]) >= datetime.fromisoformat(SPEC["slots"]["slurp"]["prepare"][0])
    ):
        raise ValueError("Changed registration")
    return source.digest(REGISTRATION)


class Guard(limits.LiveGuard):
    def __init__(self, preflight, counters, preparation):
        super().__init__(preflight, counters)
        self.cap = (400 if preparation else 2016) * limits.MIB

    def observe(self, peak=0, *, launch=False):
        reason = super().observe(peak, launch=launch)
        if not reason and peak >= self.cap:
            self.stopped = "memory_cap"
        return self.stopped


def worker_budget(rows, action):
    return sum(r["samples"] / RATE + (2.5 if action == "fallback" else 1) for r in rows) + 7


if __name__ == "__main__":
    register()
    print(source.digest(REGISTRATION))
