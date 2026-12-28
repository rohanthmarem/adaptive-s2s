from __future__ import annotations

import inspect
import os
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from ..cadence import cohort, run as cadence
from ..efficient import native, thread_count
from ..prefix import pilot as replay
from ..prefix import telemetry as trace
from . import instrument, telemetry
from .plan import API, MODES, ROOT, SETTING, SPEC, ordered, source

CHECK = replay.validate


def snapshot():
    from moonshine_voice.moonshine_api import _MoonshineLib

    return telemetry.snapshot(_MoonshineLib().lib)


def model(arm, lifecycle):
    def select(name, api):
        if name != "stock" or SETTING in os.environ:
            raise ValueError("Unexpected native setup")
        root = native.select(name, api)
        if arm in MODES:
            os.environ[SETTING] = arm
            sys.path.insert(0, str(API))
            return API
        return root

    def loaded(name, root):
        detail = native.loaded(name, root)
        lifecycle["closed"] = snapshot()
        if lifecycle["closed"]["mode"] != MODES.get(arm):
            raise ValueError("Wrong native library")
        return detail | {"probe": MODES.get(arm)}

    return SimpleNamespace(select=select, loaded=loaded)


def observe(destination, block, arm):
    from inkling_duplex.streaming_asr import StreamingTurn
    from ..cadence import worker

    lifecycle = {}

    def take_counts():
        total = thread_count.threads()
        if not lifecycle:
            stage = "warm"
        elif lifecycle["calls"] == SPEC["design"]["windows"] + 1:
            stage = "before_close"
        else:
            lifecycle["calls"] += 1
            return total
        data = snapshot()
        lifecycle[stage] = data
        source.freeze(destination.with_suffix("." + stage + ".json"), data | {"process_threads": total})
        telemetry.validate_snapshot(arm, data)
        lifecycle["calls"] = lifecycle.get("calls", 0) + 1
        return total

    with replay.prepared():
        refs, totals = cohort.load()
        packets = [r | {"block": block} for r in ordered(refs, block)]
        body = instrument.timeline(inspect.getsource(worker.measured))
        compiled = {}
        exec(compile(body, "<width-clock>", "exec", dont_inherit=True), worker.__dict__, compiled)
        record = telemetry.records(worker.Record, arm)
        with (
            patch.object(cohort, "load", return_value=(packets, totals)),
            patch.multiple(worker, native=model(arm, lifecycle), Record=record, measured=compiled["measured"],
                           thread_count=SimpleNamespace(threads=take_counts)),
            patch.object(trace, "Probe", telemetry.Probe),
            patch.object(StreamingTurn, "_timed", telemetry.timed(StreamingTurn._timed)),
            patch.object(StreamingTurn, "push", telemetry.submitted(StreamingTurn.push)),
        ):
            data = worker.observe(destination, block, arm, cadence.whisper_path())
    return data | {"lifecycle": lifecycle}


def validate(raw, path, block, arm):
    with patch.object(replay, "MODES", MODES):
        CHECK(raw, path, block, arm)
    if raw["lifecycle"]["calls"] != SPEC["design"]["windows"] + 2:
        raise ValueError("Unexpected snapshot timing")
    for key, field in (("warm", "threads"), ("before_close", "threads_after")):
        snap = raw["lifecycle"][key]
        telemetry.validate_snapshot(arm, snap)
        if source.read(path.with_suffix("." + key + ".json")) != snap | {"process_threads": raw["startup"][field]}:
            raise ValueError("Changed width snapshot")
    for row in raw["primary"]:
        for capture in row["endpoints"] + row["abandoned"]:
            for update in capture["updates"]:
                telemetry.validate_update(update, arm)


@contextmanager
def settings():
    with patch.multiple(
        replay, API=API, ROOT=ROOT, SPEC=SPEC, SETTING=SETTING, observe=observe, validate=validate,
    ):
        yield
