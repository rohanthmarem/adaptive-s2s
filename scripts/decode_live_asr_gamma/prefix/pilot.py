from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ..cadence import cohort, plan, run
from ..cadence_paired import panel
from ..efficient import native
from .plan import API, ROOT, SPEC, source, verify
from .telemetry import MODES, measured_record

PINNED = SPEC["sources"]
PANEL = Path(PINNED["panel"])
PREPARED = Path(PINNED["preparation"])
REGISTRY = Path(PINNED["historical_registry"])
SETTING = "ADAPTIVE_PREFIX_PROBE"


def build_id():
    return source.read(ROOT / "build.json")["data"]["build"]["library"]


def hashes(arm):
    files = native.pinned_api()
    if arm in MODES:
        files[native.LIB] = build_id()
    return files


@contextmanager
def prepared():
    verify({str(p): PINNED[key + "_sha256"] for p, key in (
        (PANEL, "panel"), (PREPARED, "preparation"), (REGISTRY, "historical_registry"),
    )})
    with (
        patch.multiple(run, PRIVATE=PANEL.parents[1], ROOT=PREPARED.parent),
        patch.object(plan, "LOCK", REGISTRY),
        patch.multiple(panel, ROOT=PREPARED.parent, PANEL=PANEL),
        patch.multiple(cohort, HOME=PANEL.parent, PANEL=PANEL, validate=panel.validate, load=panel.load),
    ):
        yield


def runtime():
    with prepared():
        rows, totals = run.runtime("paired")
    design = SPEC["design"]
    if (
        totals["pcm_order_sha256"] != PINNED["pcm_order_sha256"]
        or any(totals[k] != design[k] for k in ("windows", "speakers", "words", "samples"))
        or len({r["meeting"] for r in rows}) != design["meetings"]
        or totals["samples"] != design["frames"] * design["frame_samples"]
        or totals["samples"] / design["rate"] != design["per_arm_seconds"]
    ):
        raise ValueError("Unexpected reference panel")
    native.verify_api(API, hashes("shadow"))
    return rows, totals


def model(arm):
    def select(name, api):
        if name != "stock" or SETTING in os.environ:
            raise ValueError("Unexpected prior native mode")
        root = native.select(name, api)
        if arm in MODES:
            os.environ[SETTING] = arm
            sys.path.insert(0, str(API))
            root = API
        return root

    def loaded(name, root):
        from moonshine_voice.moonshine_api import _MoonshineLib

        detail = native.loaded(name, root)
        marker = getattr(_MoonshineLib().lib, "adaptive_prefix_mode", None)
        if (marker() if marker else None) != MODES.get(arm):
            raise ValueError("Unexpected native probe state")
        return detail | {"probe": MODES.get(arm)}

    return SimpleNamespace(select=select, loaded=loaded)


def observe(destination, block, arm):
    from ..cadence import worker

    with prepared():
        refs, totals = cohort.load()
        packets = [r | {"block": block} for r in refs if block < 0 or r["block"] == block]
        record = measured_record(worker.Record, arm if arm in MODES else None)
        with (
            patch.object(cohort, "load", return_value=(packets, totals)),
            patch.multiple(worker, native=model(arm), Record=record),
        ):
            return worker.observe(destination, block, arm, run.whisper_path())


def validate(raw, path, block, arm):
    journal = path.with_suffix(".jsonl")
    expected = hashes(arm)
    runtime_info = {
        "arm": "stock", "marker": None, "library": expected[native.LIB], "ort": expected[native.ORT],
        "probe": MODES.get(arm),
    }
    if (
        raw["block"] != block or raw["arm"] != arm or raw["runtime"] != runtime_info
        or raw["journal_sha256"] != source.digest(journal)
        or raw["primary"] != [json.loads(line) for line in journal.read_text().splitlines()]
    ):
        raise ValueError("Unverified worker or altered journal")
