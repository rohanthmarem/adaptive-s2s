from __future__ import annotations

import argparse
import os
from datetime import UTC, datetime
from pathlib import Path

import decode_live_asr_panel as panel
import decode_live_asr_study as first
from spoken_reasoning import digest, sha

from .. import design as gamma
from .. import receipts, report
from ..recovery import policy, run

ROOT = gamma.DIR / "cpu"
PLAN = ROOT / "protocol.json"
SEAL = ROOT / "implementation.json"
RESULT = ROOT / "development.json"
SPEC = panel.read(PLAN)
ARMS = SPEC["arms"]
ORDER = SPEC["implementation"]["order"]
SINGLE = "MOONSHINE_ORT_SINGLE_THREAD"
BASE = SPEC["candidate"]
SEED = SPEC["panel"]["seed"]
START, END = [datetime.fromisoformat(v) for v in SPEC["slot"]]


def cases():
    return [(i, arm) for i, order in enumerate((ORDER, ORDER[::-1])) for arm in order]


def path(block, arm):
    return ROOT / "batches" / f"{block}_{arm}.json"


def authorize():
    if not START <= datetime.now(UTC) < END:
        raise SystemExit("Outside CPU pilot slot")
    if not run.result_path(gamma.EXTERNAL).is_file():
        raise SystemExit("External run has not finished")
    os.environ[first.PREFIX + "FROM"] = START.isoformat()
    os.environ[first.PREFIX + "UNTIL"] = END.isoformat()


def choose(rows):
    teams = sorted({r["team"] for r in rows}, key=lambda t: panel.signature([SEED, t]))
    blocks = []
    for block in (0, 1):
        selected = []
        for j, team in enumerate(teams[block::2]):
            for kind in (("main", "long")[j % 2], "brief"):
                candidates = [r for r in rows if r["team"] == team and r["kind"] == kind]
                selected.append(min(candidates, key=lambda r: panel.signature([SEED, r["id"]])))
        blocks.append(selected)
    return blocks


def inputs():
    prior = gamma.result(gamma.DEV)
    if digest(gamma.SEAL) != SPEC["parent_seal"] or digest(prior) != SPEC["parent_output"]:
        raise ValueError("Changed reference result")
    if report.verify(gamma.DEV)["selected"] != BASE:
        raise ValueError("Unexpected streaming reference")
    panel.assets.verify()
    for file, stamp in panel.read(gamma.exposure.OUT)["paths"].items():
        if digest(Path(file)) != stamp:
            raise ValueError("Changed clock model")
    old = {}
    for number in (0, 1):
        for r in receipts.load(gamma.DEV, number, BASE)[1]:
            if r["id"] in old or r["status"] != "ok":
                raise ValueError("Missing known-good gamma reference")
            old[r["id"]] = {k: r[k] for k in ("text_digest", "output_digest")}
    blocks = choose(gamma.stage_rows(gamma.DEV))
    items = [r for block in blocks for r in block]
    if (
        len(items) != SPEC["panel"]["n"]
        or len({r["id"] for r in items}) != len(items)
        or len({r["team"] for r in items}) != 8
        or sum(r["stop"] - r["start"] for r in items) != SPEC["panel"]["total_samples"]
        or any(sha(panel.pcm(r)) != r["pcm"] for r in items)
    ):
        raise ValueError("Changed development-only pilot panel")
    files = [
        PLAN,
        gamma.SEAL,
        prior,
        panel.DATA,
        panel.assets.PINS,
        policy.SEAL,
        policy.PLAN,
        Path("src/inkling_duplex/streaming_asr.py"),
        Path("scripts/decode_live_asr_gamma/recovery/policy.py"),
        Path("scripts/decode_live_asr_gamma/recovery/run.py"),
        *Path("scripts/decode_live_asr_gamma/cpu").glob("*.py"),
        *Path("tests/test_decode_live_asr_gamma/cpu").glob("test_*.py"),
    ]
    return {
        "dependencies": {str(p): digest(p) for p in files},
        "blocks": [[r | old[r["id"]] for r in block] for block in blocks],
        "runtime": panel.read(panel.assets.PINS),
        "guard": policy.LIMITS,
    }


def confirm():
    if inputs() != panel.read(SEAL):
        raise ValueError("Changed pilot registration")


def rows(block):
    return panel.read(SEAL)["blocks"][block]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("seal", "check"))
    if parser.parse_args().action == "seal":
        panel.freeze(SEAL, inputs())
    else:
        confirm()
        print("verified", digest(SEAL))
