from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
from datetime import UTC, datetime
from pathlib import Path
from zipfile import BadZipFile

from guard_spoken_reasoning import THREAD_LIMITS

from . import inventory as inv
from .eligibility import census
from .guard import Access, Guard
from .inventory import GAMMA, POLICY, PRIVATE, ROOT

CODE = Path("scripts/decode_live_asr_gamma/cadence_feasibility")
ATTEMPT = PRIVATE / "attempt.json"
CATALOG = PRIVATE / "catalog.json"
RESULT = ROOT / "census.json"
FAILURE = ROOT / "census.failure.json"


def stamp():
    return datetime.now(UTC).isoformat()


def permissions():
    paths = {
        POLICY, inv.MANIFEST, inv.SCENARIO, inv.MANUAL, inv.MIXES,
        GAMMA / "cadence/proposal.json", GAMMA / "cadence_secondary/registration.json",
        GAMMA / "cadence_secondary/prepare.failure.json", GAMMA / "zero/protocol.json",
        GAMMA / "efficient/vctk/protocol.json", GAMMA / "efficient/vctk/secondary/protocol.json",
        GAMMA / "recordings.json", GAMMA / "exposure.json", GAMMA.parent / "inputs.json",
        Path("experiments/encoder_v6/alignment_protocol.json"),
        Path("out/encoder_v6/alignment/clips.json"), Path("out/encoder_v6/extended/shards/ssl.json"),
    }
    return Access(paths, inv.CACHE, {ATTEMPT, CATALOG, RESULT, FAILURE})


def freeze(path, value):
    encoded = json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n"
    with path.open("x") as file:
        file.write(encoded)
    return hashlib.sha256(encoded.encode()).hexdigest()


def panel_records(rows, witnesses):
    return {
        "inventory": sorted(rows, key=lambda r: r["id"]),
        "witness_ids": {k: sorted(r["id"] for r in v) for k, v in witnesses.items() if v is not None},
    }


def independent_needed(report, rule):
    witness = report["capacity"]["gap608"]["witness"]
    return (
        witness is None or witness["all"]["speakers"] < rule["min_actors"]
        or witness["by_length"]["long"]["speakers"] < rule["min_long_actors"]
    )


def failure(error):
    frame = error.__traceback__
    while frame.tb_next:
        frame = frame.tb_next
    return {
        "error": type(error).__name__, "module": Path(frame.tb_frame.f_code.co_filename).name,
        "line": frame.tb_lineno,
        "reason": str(error) if isinstance(error, (ValueError, SystemExit, PermissionError)) else None,
    }


def inventory(policy, access, guard):
    inputs = inv.Inputs()
    inputs.check(POLICY)
    for module in ("census", "guard", "eligibility", "inventory", "contingency"):
        inputs.check(CODE / (module + ".py"))
    primary, rows, examples, blocked = inv.ami(inputs, policy, access.allow, guard.sample)
    catalog = {"ami": panel_records(rows, examples)}
    alternate = {"evaluated": False}
    if independent_needed(primary, policy["contingency"]):
        from .contingency import investigate

        for path in (inv.ICSI, inv.ICSI_HELD, inv.ICSI_MIXES, inv.SPLITS):
            access.allow(path)
        try:
            alternate, other, samples = investigate(inputs, policy, guard.sample, blocked)
        except (FileNotFoundError, KeyError, ValueError, BadZipFile) as error:
            alternate = {"evaluated": False, "attempted": True, **failure(error)}
        else:
            catalog["icsi"] = panel_records(other, samples)
            if other:
                combined, witnesses = census(rows + other, policy["target_per_length"])
                alternate["with_ami"] = combined
                catalog["joint_witness_ids"] = panel_records([], witnesses)["witness_ids"]
    guard.sample()
    return {
        "ami": primary, "icsi": alternate, "metadata_sha256": inputs.fingerprints,
        "catalog_sha256": freeze(CATALOG, catalog), "scope": "metadata_only",
        "audio_verified": False, "endpoints_observed": 0, "asr_outputs": 0,
    }


def interrupt(*_):
    raise SystemExit("interrupted")


def main():
    policy = json.loads(POLICY.read_bytes())
    begin, end = map(datetime.fromisoformat, policy["slot"])
    if not begin <= datetime.now(UTC) < end:
        raise SystemExit("Outside the census slot")
    if (
        not sys.flags.no_site or not sys.dont_write_bytecode
        or os.getpriority(os.PRIO_PROCESS, 0) != 19 or RESULT.exists() or FAILURE.exists()
    ):
        raise SystemExit("Expected a fresh isolated standard-library census")
    for name in THREAD_LIMITS:
        os.environ[name] = "1"
    access = permissions()
    sys.addaudithook(access)
    PRIVATE.mkdir(mode=0o700, exist_ok=False, parents=True)
    start = {"utc": stamp(), "policy": hashlib.sha256(POLICY.read_bytes()).hexdigest()}
    freeze(ATTEMPT, start)
    guard = None
    phase = "preflight"
    signal.signal(signal.SIGTERM, interrupt)
    try:
        guard = Guard(policy["guard"], end)
        guard.start()
        phase = "inventory"
        report = inventory(policy, access, guard)
        phase = "receipt"
        guard.sample()
        evidence = {"start": start, "utc": stamp(), "guard": guard.stats.copy(), **report}
        receipt = freeze(RESULT, evidence)
        guard.sample()
        print("retained", receipt, "independent", report["icsi"]["evaluated"])
    except BaseException as error:
        if guard is not None:
            guard.stop()
        freeze(FAILURE, {
            "start": start, "utc": stamp(), "phase": phase,
            **failure(error), "guard": guard.stats if guard is not None else {},
            "invalidates_any_partial_receipt": True,
        })
        raise
    finally:
        if guard is not None:
            guard.stop()


if __name__ == "__main__":
    main()
