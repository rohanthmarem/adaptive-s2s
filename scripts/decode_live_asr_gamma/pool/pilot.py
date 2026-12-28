from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from ..efficient import native, thread_count
from ..prefix import pilot as replay
from ..prefix import telemetry as trace
from .plan import API, ROOT, SETTING, SPEC, source
from .telemetry import MODES, Probe, verify_start

REPLAY = replay.observe
CHECK = replay.validate


def marker():
    from moonshine_voice.moonshine_api import _MoonshineLib

    lib = _MoonshineLib().lib
    mode = getattr(lib, "adaptive_pool_mode", None)
    if getattr(lib, "adaptive_prefix_mode", None) is not None:
        raise ValueError("Unexpected prefix instrumentation")
    return mode() if mode else None


def model(arm):
    def select(name, api):
        if name != "stock" or SETTING in os.environ:
            raise ValueError("Unexpected inherited ORT mode")
        root = native.select(name, api)
        if arm in MODES:
            os.environ[SETTING] = arm
            sys.path.insert(0, str(API))
            root = API
        return root

    def loaded(name, root):
        detail = native.loaded(name, root)
        if marker() != MODES.get(arm):
            raise ValueError("Unexpected loaded pool mode")
        return detail | {"probe": MODES.get(arm)}

    return SimpleNamespace(select=select, loaded=loaded)


def observe(destination, block, arm):
    from ..cadence import worker

    attempts = []

    def threads():
        value = thread_count.threads()
        if not attempts:
            attempts.append(value)
            mode = marker()
            source.freeze(destination.with_suffix(".startup.json"), {
                "arm": arm, "block": block, "mode": mode, "threads": value,
            })
            if mode != MODES.get(arm):
                raise ValueError("Wrong mode before first observation")
            verify_start(arm, value)
        return value

    with (
        patch.object(worker, "thread_count", SimpleNamespace(threads=threads)),
        patch.object(replay, "MODES", MODES),
        patch.object(trace, "Probe", Probe),
    ):
        result = REPLAY(destination, block, arm)
    if attempts != [result["startup"]["threads"]]:
        raise ValueError("Missing startup preflight")
    return result


def validate(raw, path, block, arm):
    verify_start(arm, raw["startup"]["threads"])
    if source.read(path.with_suffix(".startup.json")) != {
        "arm": arm, "block": block, "mode": MODES.get(arm), "threads": raw["startup"]["threads"],
    }:
        raise ValueError("Changed preflight marker")
    with patch.object(replay, "MODES", MODES):
        CHECK(raw, path, block, arm)


@contextmanager
def settings():
    with patch.multiple(
        replay, API=API, ROOT=ROOT, SPEC=SPEC, SETTING=SETTING, model=model, observe=observe, validate=validate,
    ):
        yield
