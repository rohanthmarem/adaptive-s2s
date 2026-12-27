from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from statistics import median

from scripts.synthesis_fast.bundle import ROOT, digest
from scripts.synthesis_fast.study import checksum
from scripts.synthesis_margin.cases import DEV, DELAYS_MS, Block
from scripts.synthesis_margin.plan import RESULTS as PRIOR
from scripts.synthesis_margin.plan import sources as previous_sources

RESULTS = ROOT / "experiments/synthesis/fourier"
HERE = Path(__file__).resolve().parent
PROTOCOL = RESULTS / "protocol.json"
PIN = "05c6acdba62241d29203b337ff6ba3ba4105406f21bd940ae46bfbfc23c77da4"
RULES = json.loads(PROTOCOL.read_text())
ARMS = tuple(RULES["evaluation"]["arms"])
DILATIONS = (1, 3, 5)
NAMES = ("preparation", "operator", "direct", "pack", "forward", "mix", "inverse", "write")
CLOCKS = ("wall_ms", "cpu_ms")
LIMITS = RULES["resource"]


def verify_sources():
    parent = RULES["parent"]
    prior = PRIOR / "development.json"
    if (digest(PROTOCOL) != PIN or digest(prior) != parent["development_result_sha256"]
            or digest(PRIOR / "protocol.json") != parent["protocol_sha256"]):
        raise ValueError("Changed development or source registration")
    data = json.loads(prior.read_text())
    old = previous_sources()
    if (data["source_commit"] != parent["uncropped_source"] or data["source_sha256"] != old
            or parent["input_sha256"] != checksum([[asdict(x) for x in trio] for trio in DEV])
            or RULES["evaluation"]["interrupt_ms"] != list(DELAYS_MS)):
        raise ValueError("Changed source, input, or interruption budget")
    files = [*HERE.glob("*.py"), *HERE.glob("*.cpp"), ROOT / "tests/test_synthesis_fourier.py", PROTOCOL]
    return old | {str(path.relative_to(ROOT)): digest(path) for path in files}


def schedule():
    for repeat in range(RULES["evaluation"]["repeats"]):
        pair, backwards = divmod(repeat, 2)
        trios = [(i + 2 * pair) % len(DEV) for i in range(len(DEV))]
        for group in trios[::-1] if backwards else trios:
            arms = tuple(ARMS[(group + pair + j) % len(ARMS)] for j in (0, 1, 3, 2))
            positions = tuple((group + pair + k) % 3 for k in range(3))
            yield Block(repeat, group, arms[::-1] if backwards else arms,
                        positions[::-1] if backwards else positions, (group + repeat + 1) % 3)


def jobs():
    for block in schedule():
        for arm in block.arms:
            yield f"{block.repeat}-{block.group}-{arm}", dict(
                kind="block", arm=arm, group=block.group, repeat=block.repeat,
                positions=list(block.positions), cold=block.cold,
            )
    for arm in ARMS:
        yield "cancel-" + arm, dict(kind="cancel", arm=arm)


def seal(directory, identity):
    hashes = {}
    for name, job in jobs():
        folder = directory / name
        if json.loads((folder / "job.json").read_text()) != job | dict(identity=identity):
            raise ValueError("Changed request")
        hashes[name] = digest(folder / "record.json")
    return dict(jobs=len(hashes), sha256=checksum(hashes), identity=identity)


def routing(timings):
    selected = {}
    widths = RULES["kernel"]["lengths"]
    for d in DILATIONS:
        results = {x["length"]: x for x in timings if x["dilation"] == d}
        if sorted(results) != widths:
            raise ValueError("Incomplete shape grid")
        selected[str(d)] = 0
        for lower in widths[1:]:
            rows = [row for n, row in results.items() if n >= lower]
            if all(
                all(row["fourier"][key] < row["direct"][key] for row in rows)
                and sum(row["fourier"][key] for row in rows) <= 0.93 * sum(row["direct"][key] for row in rows)
                for key in CLOCKS
            ):
                selected[str(d)] = lower
                break
    return selected


def aggregate(samples):
    if not samples:
        raise ValueError("Empty measurements")
    return {key: median(item[key] for item in samples) for key in CLOCKS}


def ratios(original, trial):
    return {clock: trial[clock] / original[clock] for clock in CLOCKS}


def dispatch(length, minimum):
    return bool(minimum and length >= minimum)
