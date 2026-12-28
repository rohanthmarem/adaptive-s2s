from __future__ import annotations

import os
import resource
import unittest
from datetime import UTC, datetime
from pathlib import Path

from ..zero import plan as base
from ..zero.plan import HOME, PREFIX, SPEC, isolate, limits, source, stamp
from .schedule import RATE

ROOT = Path("experiments/decode/live_asr/gamma/cadence")
PRIVATE = Path("out/decode/live_asr/gamma/cadence")
CODE = Path("scripts/decode_live_asr_gamma/cadence")
LOCK = ROOT / "registration.json"
SCHEDULE = ROOT / "schedule.json"
PROPOSAL = ROOT / "proposal.json"
DESIGN = source.read(PROPOSAL)
STUDY = DESIGN["proposal"]
ORDER = ((0, "stock"), (0, "cadence"), (1, "cadence"), (1, "stock"))
DURATIONS = {"synthetic": 60, "prepare": 120, "paired": 780}


def slot(action):
    times = source.read(SCHEDULE)
    previous, cutoff = map(datetime.fromisoformat, times["approved_utc"])
    for key, seconds in DURATIONS.items():
        begin, end = map(datetime.fromisoformat, times[key])
        if (
            begin.tzinfo != UTC or end.tzinfo != UTC or not previous <= begin < end <= cutoff
            or (end - begin).total_seconds() > seconds
        ):
            raise ValueError("Invalid schedule")
        previous = end
    start, stop = times[action]
    if not start <= stamp() < stop:
        raise SystemExit("Outside assigned window")
    os.environ[PREFIX + "FROM"] = start
    os.environ[PREFIX + "UNTIL"] = stop
    return [start, stop]


def inputs():
    paths = [
        PROPOSAL, SCHEDULE, ROOT / "prior.json", ROOT.parent / "recordings.json", ROOT.parent / "exposure.json",
        ROOT.parent / "recovery/confirmation.json", ROOT.parent.parent / "inputs.json",
        Path("experiments/encoder_v6/audio_call_predictions.json"),
        Path("data/conversation/manifest.json"), Path("data/conversation/ami_scenario/manifest.json"),
        Path("experiments/encoder_v6/alignment_protocol.json"), Path("experiments/encoder_v6/extended_protocol.json"),
        Path("out/encoder_v6/gamma232_units/projection.json"), Path("scripts/v6_audio_call.py"),
        *(Path("scripts") / (name + ".py") for name in (
            "decode_whisper_probe", "decode_ct2_guard", "decode_note_order", "decode_note_study",
            "decode_whisper_study", "decode_release_guard", "spoken_reasoning_numbers",
        )),
        *sorted(CODE.glob("*.py")),
        *(CODE.parent / (k + ".py") for k in ("exposure", "sources", "diagnostics")),
    ]
    return base.inputs() | {str(p): source.digest(p) for p in paths}


def register():
    from ..zero import resources

    slot("synthetic")
    failure = ROOT / "checks.failure.json"
    if PRIVATE.exists() or LOCK.exists() or failure.exists():
        raise FileExistsError("Attempt already recorded")
    preflight = None

    def check():
        preflight.require()
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >= 80 * 2**20:
            raise SystemExit("Synthetic memory limit")

    def checks():
        from . import prior, test_runner, test_schedule

        for path in sorted(CODE.glob("*.py")):
            compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
        cases = unittest.TestSuite(
            unittest.defaultTestLoader.loadTestsFromModule(m) for m in (test_schedule, test_runner)
        )
        outcome = unittest.TextTestRunner().run(cases)
        if not outcome.wasSuccessful():
            raise SystemExit("Synthetic checks failed")
        evidence = prior.evidence()
        if evidence != source.read(ROOT / "prior.json"):
            raise SystemExit("Historical aggregate changed")
        return {"tests": outcome.testsRun, "historical_match": True, "files": inputs()}

    try:
        preflight = resources.Preflight(True)
        preflight.start()
        result = limits.watched(checks, check)
        check()
        slot("synthetic")
    except BaseException as error:
        source.freeze(failure, {
            "utc": stamp(), "reason": str(error), "type": type(error).__name__,
            "guard": preflight.record() if preflight is not None else {},
        })
        raise
    source.freeze(LOCK, result | {
        "utc": stamp(), "order": ORDER, "limits": limits.GUARD, "authorization": source.read(SCHEDULE),
        "guard": preflight.record(), "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    })


def verify():
    data = source.read(LOCK)
    if (
        data["files"] != inputs() or data["limits"] != limits.GUARD
        or data["order"] != [list(a) for a in ORDER] or data["authorization"] != source.read(SCHEDULE)
        or not data["tests"] or not data["historical_match"]
        or not data["authorization"]["synthetic"][0] <= data["utc"] < data["authorization"]["synthetic"][1]
    ):
        raise ValueError("Changed registration")
    return source.digest(LOCK)
