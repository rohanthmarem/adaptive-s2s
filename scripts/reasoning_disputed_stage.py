from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import time
from pathlib import Path

from scripts.reasoning_audio_repair.common import (
    ROOT, Rejected, check_id, checkpoint, encoded, now, offline, pin, require, show, write_once,
)
from scripts.reasoning_audio_repair.guard import git_blob, supervise, window
from scripts.reasoning_audio_repair.stages import bound_worker, inspect_bounded
from scripts.reasoning_direct_store import parse, read
from scripts.reasoning_disputed import PLAN, PROTOCOL, SOURCE, WORK
from scripts.reasoning_disputed_input import AUDIO_FIELDS, MAX_STORED, RESERVE, prepare, transfer


STEPS = {"synthetic": (550, 35), "transfer": (150, 70), "census": (550, 60)}
PREVIOUS = {"transfer": "synthetic", "census": "transfer"}
MODULE = "scripts.reasoning_disputed_stage"
DESIGN = PROTOCOL.with_name("design.json")
TESTS = "test_reasoning_disputed.py"


def pinned(path, digest):
    require(path.resolve() == path and path.is_relative_to(ROOT) and path.stat().st_size <= 2**20
            and re.fullmatch("[0-9a-f]{40}", digest) and git_blob(path) == digest, "source_pin")


def artifact(registry):
    require(re.fullmatch("[0-9a-f]{40}", registry), "registry_key")
    folder = WORK / "checks" / registry
    require(folder.resolve() == folder, "output_redirect")
    return folder


def validate_report(stage, report, count):
    if stage == "synthetic":
        require(report == {"tests": count} and type(count) is int and count > 0, "synthetic_report")
    elif stage == "transfer":
        require(report == {"bytes": SOURCE["bytes"], "sha256": SOURCE["sha256"], "projected_rows": 0},
                "transfer_report")
    else:
        integers = {"rows", "clips", "unique_pcm", "unique_flac", "stored_bytes", "unique_frames",
                    "total_frames", "max_frames", "audio_components", "largest_audio_component"}
        require(stage == "census" and set(report) == integers | {"index_pin", "fields"}
                and all(type(report[k]) is int and report[k] > 0 for k in integers), "census_keys")
        check_id(report["index_pin"])
        rows = SOURCE["rows"]
        require(report["fields"] == list(AUDIO_FIELDS) and report["rows"] == rows
                and rows <= report["clips"] <= rows * len(AUDIO_FIELDS)
                and report["unique_pcm"] <= report["unique_flac"] <= report["clips"]
                and report["max_frames"] <= report["unique_frames"] <= report["total_frames"]
                and report["unique_frames"] * 4 == report["stored_bytes"] <= MAX_STORED
                and report["audio_components"] <= rows and report["largest_audio_component"] <= rows, "census_counts")


def predecessor(stage, previous, design_key, count):
    if stage == "synthetic":
        require(previous is None, "unexpected_parent")
        return
    record = artifact(previous["pin"]) / "receipt.json"
    require(record.resolve() == record, "receipt_redirect")
    proof = read(record)
    require(proof.pop("sha256") == pin(proof) == check_id(previous["receipt"]), "receipt_seal")
    require(proof["study"] == "P32" and proof["pin"] == previous["pin"] and proof["design"] == design_key
            and proof["stage"] == PREVIOUS[stage] and proof["ok"] is True and proof["max_pressure"] == 1
            and proof["controller_count"] == proof["growth_mib"] == proof["new_swapouts"] == 0, "prior_guard")
    validate_report(proof["stage"], proof["report"], count)
    predecessor(proof["stage"], proof["previous"], design_key, count)


def registration(stage, name, registry):
    require(re.fullmatch(r"slot_[a-z0-9_]+", name), "slot_name")
    path = PROTOCOL.with_name(name + ".json")
    pinned(path, registry)
    slot = read(path)
    pinned(DESIGN, slot["design"])
    design = read(DESIGN)
    require(design["study"] == slot["study"] == PLAN["study"] == "P32" and slot["stage"] == stage
            and slot["controllers"] == [] and design["bounds"][stage] == list(STEPS[stage])
            and design["minimum_gib"] == {"launch": 9, "live": 7}
            and design["pressure"] == 1 and design["stable_seconds"] == 5, "registration")
    files = design["files"]
    require(all(str(p.relative_to(ROOT)) in files for p in (PROTOCOL, Path(__file__).resolve(),
            ROOT / "scripts/reasoning_disputed.py", ROOT / "scripts/reasoning_disputed_input.py",
            ROOT / "tests" / TESTS)), "missing_pin")
    for filename, digest in files.items():
        pinned(ROOT / filename, digest)
    predecessor(stage, slot["previous"], slot["design"], design["tests"])
    return slot, design["tests"]


def execute(args):
    stage = args.stage
    slot, count = registration(stage, args.record, args.pin)
    cap, seconds = STEPS[stage]
    limits = window(*slot["window"], cap)
    if args.worker:
        require(os.environ.get("P32_PARENT") == str(os.getppid()) and stage in PREVIOUS, "supervisor")
        report = transfer() if stage == "transfer" else prepare()
        validate_report(stage, report, count)
        show(report)
        return 0
    os.umask(0o077)
    env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "TZ", "TMPDIR") if k in os.environ}
    os.environ.clear()
    os.environ.update(env)
    offline()
    sys.path.insert(0, str(ROOT / "scripts"))
    from scripts.reasoning_styletalk_stage import Guard, code

    class StudyGuard(Guard):
        def check(self, launch=False, child=0):
            super().check(launch, child)
            require(self.log["growth_mib"] == self.log["new_swapouts"] == 0, "swap")
            require(shutil.disk_usage(ROOT).free >= RESERVE, "disk")
            if launch and time.monotonic() - self.start >= 5:
                require(not inspect_bounded([]), "controller")
                self.log["controller_count"] = 0
                bound_worker(self, seconds, time.monotonic())

    folder = artifact(args.pin)
    folder.mkdir(mode=0o700, parents=True)
    output = folder / "run.log"
    watch = StudyGuard({"schema": limits}, args.pin, checkpoint(Path(__file__)))
    watch.log.update(study="P32", design=slot["design"], limits=limits, stage=stage, previous=slot["previous"])
    command = [sys.executable, "-B", "-u", "-m"]
    if stage == "synthetic":
        command.extend(["unittest", "discover", "-s", "tests", "-p", TESTS, "-f"])
    else:
        os.environ["P32_PARENT"] = str(os.getpid())
        command.extend([MODULE, *sys.argv[1:], "--worker"])
    try:
        supervise(watch, command, output)
        registration(stage, args.record, args.pin)
        require(output.stat().st_size <= 8192, "report_size")
        content = output.read_bytes()
        if stage == "synthetic":
            require(f"Ran {count} tests in ".encode() in content and content.strip().endswith(b"\nOK"), "tests")
            report = {"tests": count}
        else:
            report = parse(content)
        validate_report(stage, report, count)
        watch.log["report"] = report
        watch.check()
        watch.log["ok"] = True
    except Exception as exc:
        watch.log["stop"] = str(exc) if isinstance(exc, Rejected) else code(exc)
    watch.log["end_utc"] = now()
    if output.is_file():
        watch.log["output_sha256"] = checkpoint(output)
    key = pin(watch.log)
    write_once(folder / "receipt.json", encoded({**watch.log, "sha256": key}) + b"\n")
    show({"receipt": key, **watch.log})
    return int(not watch.log["ok"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STEPS)
    parser.add_argument("--record", required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--worker", action="store_true")
    try:
        return execute(parser.parse_args())
    except Exception as exc:
        reason = str(exc) if isinstance(exc, Rejected) else type(exc).__name__
        show({"rejected": reason if re.fullmatch("[a-zA-Z_0-9]+", reason) else "runtime"})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
