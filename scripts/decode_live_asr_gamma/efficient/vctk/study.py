from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from spoken_reasoning import write_json

from ...cpu import capture
from .. import design as d
from .. import native, replication, report, run, thread_count
from . import analysis, cohort, prepare
from . import source as s

MODULE = "decode_live_asr_gamma.efficient.vctk.study"
DESIGN = s.SPEC["design"]
SEAL = s.ROOT / "implementation.json"
RESULT = s.ROOT / "confirmation.json"
FAILURE = s.ROOT / "interruption.json"


def rows(block):
    return [r for r in s.read(cohort.PANEL)["rows"] if r["block"] == block]


def cases():
    return [(i, arm) for i, order in enumerate(DESIGN["order"]) for arm in order]


def batch(block, arm):
    return s.ROOT / "batches" / f"{block}_{arm}.json"


def observations(block, arm):
    return s.PRIVATE / f"{block}_{arm}.jsonl"


def budget(block):
    samples = [r["stop"] for r in rows(block)]
    return sum(samples) / 16000 + len(samples) * DESIGN["timeout_s"] + 7


def frozen():
    prior = replication.confirm()
    panel = s.read(cohort.PANEL)
    preparation = s.read(prepare.SUPERVISION)
    guard = preparation["guard"]
    prep_start, prep_end = map(datetime.fromisoformat, prepare.LIMITS["utc"])
    begin, stop = (datetime.fromisoformat(guard[k]) for k in ("start", "stop"))
    if (
        not prep_start <= begin < stop <= prep_end
        or guard["stable_s"] < prepare.LIMITS["stable_s"]
        or prepare.check(
            guard["min_available_gib"], guard["min_free_mib"], guard["pressure"], guard["peak_mib"],
            guard["growth_mib"], guard["swapouts"] - guard["initial_swapouts"], True,
            (prep_end - stop).total_seconds(),
        )
        or [log["status"] for log in preparation["runs"]] != [0, 0]
    ):
        raise ValueError("Unverified preparation guard")
    d.check_hashes(preparation["code"])
    cohort.validate(panel["rows"])
    if (
        s.digest(replication.RESULT) != DESIGN["pilot_sha256"]
        or prior["guard"] != d.GUARD or DESIGN["order"] != [["stock", "park4"], ["park4", "stock"]]
        or preparation["panel"] != s.digest(cohort.PANEL)
        or s.read(cohort.LOCK)["protocol"] != s.digest(s.PLAN)
        or s.read(cohort.LOCK)["source"] != s.digest(s.PROVENANCE)
        or panel["lock"] != s.digest(cohort.LOCK)
        or panel["rate"] != d.panel.SR or panel["pad"] != d.panel.PAD
        or panel["samples_per_arm"] != sum(r["stop"] for r in panel["rows"])
        or panel["frames_per_arm"] != sum((r["stop"] + 511) // 512 for r in panel["rows"])
        or panel["words_per_arm"] != sum(r["ref"] for r in panel["rows"])
    ):
        raise ValueError("Changed trial inputs, design or preparation")
    paths = [
        cohort.PANEL, cohort.LOCK, s.PLAN, s.PROVENANCE, prepare.SUPERVISION,
        replication.LOCK, replication.RESULT, replication.SEAL,
    ]
    return {str(p): s.digest(p) for p in paths}


def registration():
    start, end = d.slot()
    if (end - start).total_seconds() > DESIGN["maximum_slot_s"]:
        raise SystemExit("Oversized study slot")
    d.home()
    files = frozen()
    proof = s.ROOT / "verified.json"
    if s.read(proof)["preparation"] != files[str(prepare.SUPERVISION)] or s.read(proof)["run"]["status"]:
        raise ValueError("Unverified preparation")
    files[str(proof)] = s.digest(proof)
    if s.digest(s.STAGE) != s.read(cohort.LOCK)["staging_sha256"]:
        raise ValueError("Changed private manifest")
    d.panel.assets.verify()
    paths = s.read(d.pilot.gamma.exposure.OUT)["paths"]
    d.check_hashes({p: stamp for p, stamp in paths.items() if p.startswith("out/encoder_v6/")})
    build = native.verify_build()
    if build != s.read(replication.SEAL)["build"]:
        raise ValueError("Different native implementation")
    cohort.references()
    for r in s.read(cohort.PANEL)["rows"]:
        cohort.audio(r)
    return {"slot": [start.isoformat(), end.isoformat()], "files": files, "build": build, "limits": d.GUARD}


def worker(block, arm):
    if (
        (block, arm) not in cases() or not SEAL.exists()
        or os.environ.get(d.first.PREFIX + "PARENT") != str(os.getppid()) or os.getpgrp() != os.getpid()
        or s.read(SEAL)["slot"] != [t.isoformat() for t in d.slot()]
    ):
        raise SystemExit("Expected the authorized study supervisor")
    refs = cohort.references()
    targets = rows(block)
    scores = []
    measure = capture.measure

    def measured(adapter, meter, audio, *, paced=True):
        result = measure(adapter, meter, audio, paced=paced)
        if paced:
            target = targets[len(scores)]
            raw = meter.next_turn.finished_text
            errors = {"id": target["id"], **analysis.score(result, raw, refs[target["kind"]])}
            scores.append(errors)
            line = {"id": target["id"], "raw": raw, "timing": result, "errors": errors}
            stream.write(json.dumps(line, allow_nan=False) + "\n")
            stream.flush()
        return result

    with (
        observations(block, arm).open("x") as stream,
        patch.object(capture, "threads", thread_count.threads), patch.object(capture.d, "rows", rows),
        patch.object(capture.observe, "samples", lambda item, phase: cohort.audio(item)),
        patch.object(capture, "measure", measured),
    ):
        run.child("worker", block, arm)
    path = Path(os.environ[d.first.PREFIX + "RESULT"])
    write_json(path, s.read(path) | {"scores": scores, "journal": s.digest(observations(block, arm))})


def confirm_raw(data, block, arm):
    refs = cohort.references()
    path = observations(block, arm)
    if s.digest(path) != data["journal"]:
        raise ValueError("Changed measurements")
    with path.open() as trace:
        for raw, timed, counted in zip(trace, data["rows"], data["scores"], strict=True):
            log = json.loads(raw)
            score = {"id": timed["id"], **analysis.score(timed, log["raw"], refs[timed["kind"]])}
            if (
                log["id"] != timed["id"] or score != counted or score != log["errors"]
                or log["timing"] != {k: v for k, v in timed.items() if k not in ("id", "team", "kind")}
            ):
                raise ValueError("Unreconciled worker score")


def collect(private):
    seal = s.read(SEAL)
    proof = s.ROOT / "verified.json"
    if (
        (frozen() | {str(proof): s.digest(proof)}) != seal["files"] or seal["limits"] != d.GUARD
        or seal["build"] != s.read(replication.SEAL)["build"]
    ):
        raise ValueError("Changed confirmation seal")
    prior = seal["preflight"]
    report.check_resource(prior, preflight=True)
    previous = datetime.fromisoformat(seal["slot"][0]).timestamp()
    files = {}
    batches = []
    for block, arm in cases():
        path = batch(block, arm)
        data = s.read(path)
        with patch.object(d, "SEAL", SEAL), patch.object(d.pilot, "rows", rows):
            report.check_batch(data, seal, block, arm)
        guard = data["guard"]
        current = guard["resource"]
        start = datetime.fromisoformat(guard["start"]).timestamp()
        if (
            start + 0.001 < previous or current["samples"] <= prior["samples"]
            or current["initial_swapouts"] != prior["initial_swapouts"]
        ):
            raise ValueError("Unexpected worker order or guard reset")
        if private:
            confirm_raw(data, block, arm)
        prior = current
        previous = start + guard["elapsed_s"]
        files[str(path)] = s.digest(path)
        batches.append(data)
    return {
        "scope": s.SPEC["scope"], "seal": s.digest(SEAL), "files": files,
        "runs": [b["guard"] for b in batches], **analysis.analyze(s.read(cohort.PANEL)["rows"], batches),
    }


def execute():
    d.slot()
    d.home()
    if any(p.exists() for p in (SEAL, RESULT, FAILURE, s.ROOT / "batches")):
        raise FileExistsError("Preserve all first-read confirmation attempts")
    guard = run.Guard()
    try:
        guard.start()
        report.check_resource(guard.record(), preflight=True)
        registered = registration()
        guard.require()
        report.check_resource(guard.record(), preflight=True)
        if guard.remaining < sum(budget(i) for i, _ in cases()) + 20:
            raise SystemExit("Insufficient slot for all workers and verification")
        s.freeze(SEAL, registered | {"preflight": guard.record()})
        for block, arm in cases():
            if guard.remaining < budget(block) + 20:
                raise SystemExit("Insufficient time for next worker")
            with (
                patch.object(d, "SEAL", SEAL), patch.object(d.pilot, "rows", rows),
                patch.object(run, "MODULE", MODULE),
            ):
                run.launch(guard, batch(block, arm), block, arm)
        guard.require()
        if registration() != registered:
            raise ValueError("Changed registration during study")
        s.freeze(RESULT, collect(private=True))
        guard.require()
        print("result", s.digest(RESULT), s.read(RESULT)["decision"])
    except BaseException as exc:
        s.freeze(FAILURE, {
            "time": datetime.now(UTC).isoformat(), "error": str(exc), "guard": guard.record(),
            "completed": [str(batch(i, a)) for i, a in cases() if batch(i, a).exists()],
        })
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "worker", "check", "private"))
    parser.add_argument("block", nargs="?", type=int)
    parser.add_argument("arm", nargs="?")
    args = parser.parse_args()
    os.setpriority(os.PRIO_PROCESS, 0, d.GUARD["nice"])
    if args.action == "worker":
        worker(args.block, args.arm)
    elif args.action in ("check", "private"):
        if collect(private=args.action == "private") != s.read(RESULT):
            raise ValueError("Changed confirmation report")
        print("verified", s.digest(RESULT))
    else:
        signal.signal(signal.SIGTERM, run.study.stop)
        with d.panel.SEAL.open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute()


if __name__ == "__main__":
    main()
