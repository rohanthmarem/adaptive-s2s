from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import apple_runtime, paired, slim_pilot, slim_stage, stages, weight_header
from .common import CONFIG, ROOT, WORK, Rejected, check_id, checkpoint, now, offline, require, seal, show
from .guard import supervise, window
from .measure_asr import silent_runtime


CHECK = "check-slim-pilot"
PILOT = "slim-pilot"
BOUNDS = {CHECK: (150, 7, 5.5, 25), PILOT: (5120, 12, 7, 300)}
REMAINING = {CHECK: 40, PILOT: 360}
TESTS = 22 + 16
MODULE = "scripts.reasoning_audio_repair."
WORKER = "P30_PILOT_OWNER"
ORIGINAL = "paired_decode_first_window"


def spec(name, digest):
    require(re.fullmatch(r"slim_pilot_slot_[a-z0-9_]+", name)
            and re.fullmatch(r"[0-9a-f]{40}", digest), "slot_name")
    return slim_stage.pinned(CONFIG.with_name(name + ".json"), digest)


def sources(design):
    base = slim_stage.runtime_design(design["design"])
    revision = slim_stage.pinned(CONFIG.with_name("slim_format.json"), design["format_fix"])
    require(revision["design"] == design["design"], "base_revision")
    files = slim_stage.format_sources(base["files"], revision["files"])
    directory = Path(__file__).resolve().parent.relative_to(ROOT)
    added = {str(directory / name) for name in ("slim_pilot.py", "slim_pilot_stage.py", "test_slim_pilot.py")}
    require(set(design["files"]) == added and added.isdisjoint(files), "pilot_scope")
    apple_runtime.source_pins(ROOT, files | design["files"])
    original = CONFIG.with_name(ORIGINAL + ".json")
    prior = slim_stage.pinned(original, design["original"])
    prompts = design["prompts"]
    require(files[str(original.relative_to(ROOT))] == design["original"]
            and prior["previous"]["pin"] == prompts["pin"] and prior["prompt_receipt"] == prompts["receipt"]
            and len(prior["files"]) == prompts["original_files"] == 56
            and all(files.get(path) == key for path, key in prior["files"].items()), "original_sources")


def constraints(stage, record, design):
    cap, launch, live, seconds = BOUNDS[stage]
    limits = {"combined_mib": cap, "minimum_gib": {"launch": launch, "live": live},
              "worker_seconds": seconds, "max_pressure": 1, "new_swapouts": 0,
              "swap_growth_mib": 0, "preflight_seconds": 5, "attempts": 1}
    require(record["study"] == design["study"] == "P30" and record["stage"] == stage
            and record["controllers"] == [] and record["metal"] is (stage == PILOT)
            and record["generation"] is (stage == PILOT) and design["tests"] == TESTS
            and record["limits"] == design["bounds"][stage] == limits
            and record["window"] == record["authorized_window"], "pilot_limits")


def utc(value):
    point = datetime.fromisoformat(value)
    require(point.tzinfo == timezone.utc, "slot_utc")
    return point.timestamp()


def admission(record, current):
    stage = record["stage"]
    start, stop = map(utc, record["window"])
    require(start <= current <= stop - REMAINING[stage] and utc(record["registered_utc"]) <= current,
            "pilot_window")
    if stage == CHECK:
        require("status" not in record and "previous" not in record, "fixture_scope")
        return
    status = record["status"]
    host = status["host"]
    before, after = map(utc, record["status_window_utc"])
    require(start <= before and before + 5 <= after == utc(status["observed_utc"])
            and after <= utc(record["registered_utc"]) and 0 <= current - after <= 30, "status_clock")
    require(status["checked"] is True and status["ready"] is True and status["exit_code"] == 0
            and status["allocation"] is False and status["accounts"] == ["FREE", "FREE"]
            and status["route"] == "local_offline_apple_decoder" and host["pressure"] == 1
            and host["minimum_gib"] >= 12 and host["swap_change_mib"] <= 0
            and host["controllers"] == host["new_swapouts"] == host["growth_mib"] == 0
            and host["controller_rss_kib"] == {}, "status_gate")


def fixtures(record, design, previous):
    entry = record["previous"]
    require(entry["stage"] == CHECK and entry["receipt"] == check_id(previous), "fixture_link")
    registry = spec(entry["record"], entry["pin"])
    constraints(CHECK, registry, design)
    require(registry["design"] == record["design"], "fixture_revision")
    guard = stages.guard_receipt(CHECK, entry["pin"], previous)
    require(guard["freeze"] == checkpoint(Path(__file__)) and guard["previous"] is None
            and guard["report"] == {"tests": TESTS} and guard["worker_seconds"] == 25
            and guard["max_pressure"] == 1 and guard["peak_mib"] <= 150
            and guard["controller_count"] == guard["growth_mib"] == guard["new_swapouts"] == 0,
            "fixture_guard")


def comparison(design):
    link = design["parity"]
    saved = slim_stage.pinned(CONFIG.with_name("slim_format_parity_result.json"), link["result"])
    require(saved["design"] == design["design"] and saved["format_fix"] == design["format_fix"]
            and saved["slot"]["record"] == link["record"] and saved["slot"]["pin"] == link["pin"],
            "parity_revision")
    prior = saved["previous"]["receipt"]
    inventory, identity, _, runtime = slim_stage.registration(slim_stage.PARITY, link["record"], link["pin"], prior)
    proof = stages.guard_receipt(slim_stage.PARITY, link["pin"], link["receipt"])
    require(saved["guard"] == {**proof, "receipt": link["receipt"]} and proof["previous"] == prior
            and proof["freeze"] == checkpoint(Path(slim_stage.__file__)) and proof["max_pressure"] == 1
            and proof["controller_count"] == proof["growth_mib"] == proof["new_swapouts"] == 0,
            "parity_guard")
    report = proof["report"]
    require(report["reference_pin"] == identity == link["reference"] and report["bytes"] == link["bytes"]
            and report["tensors"] == link["tensors"] and report["checkpoint_layout"] == "blob", "parity_proof")
    reference = slim_pilot.Reference(inventory, report)
    reference.compare(report)
    return reference, runtime


def inputs(record, design):
    link = design["prompts"]
    original = stages.registered(ORIGINAL, design["original"], "paired-decode", link["receipt"])
    stages.registered(link["record"], link["pin"], "paired-prompts", original["tests_receipt"])
    values = paired.readiness({**original, "status": record["status"]})
    guard = stages.guard_receipt("paired-prompts", link["pin"], link["receipt"])
    report = guard["report"]
    paired.validate_prompt(report)
    require(report["pin"] == link["gate"] and report["tasks"] == link["dialogues"] == 6
            and report["clips"] == link["clips"] == 19 and report["eligible"] == link["requests"] == 24
            and report["total_tokens"] == 5340 and report["overflow"] == 0, "changed_pilot")
    return values, report


def registration(args, current=None):
    record = spec(args.record, args.pin)
    design = slim_stage.pinned(CONFIG.with_name("slim_pilot_design.json"), record["design"])
    constraints(args.stage, record, design)
    if current is not None:
        admission(record, current)
    sources(design)
    if args.stage == CHECK:
        require(args.prior_receipt is None and not args.worker, "unexpected_worker")
        return record, None
    fixtures(record, design, args.prior_receipt)
    reference, runtime = comparison(design)
    values, prompts = inputs(record, design)
    return record, (values, prompts, reference, runtime)


def failure(exc):
    reason = slim_stage.worker_failure(exc)
    if not reason.startswith("worker_"):
        return reason
    sites = ((globals(), "slot"), (vars(slim_pilot), "binding"), (vars(paired), "paired"),
             (vars(slim_pilot.generation), "decoder"), (vars(slim_pilot.pilot_generation), "pilot"))
    frame = exc.__traceback__
    site = "worker"
    while frame:
        for namespace, label in sites:
            if frame.tb_frame.f_globals is namespace:
                site = f"{label}_L{frame.tb_lineno}"
                break
        frame = frame.tb_next
    return site + reason[len("worker"):]


def run(args):
    if args.worker:
        require(args.stage == PILOT and os.environ.get(WORKER) == str(os.getppid()), "supervisor")
        with silent_runtime():
            record, payload = registration(args)
            start, stop = map(utc, record["window"])
            require(start <= time.time() < stop - 2, "worker_window")
            values, prompts, reference, runtime = payload
            with apple_runtime.bound(runtime):
                result = slim_pilot.run(values, prompts, reference)
        show(result)
        return 0

    record, payload = registration(args, time.time())
    cap, launch_gib, live_gib, seconds = BOUNDS[args.stage]
    limits = window(*record["window"], cap)
    limits["minimum_gib"] = {"launch": launch_gib, "live": live_gib}
    if args.stage == PILOT:
        limits["disk_gib"] = {"launch": 2, "live": 2}
    os.umask(0o077)
    keep = {k: os.environ[k] for k in ("LANG", "LC_ALL", "PATH", "TZ", "TMPDIR") if k in os.environ}
    os.environ.clear()
    os.environ.update(keep)
    offline()
    sys.path.insert(0, str(ROOT / "scripts"))
    from scripts.reasoning_styletalk_stage import Guard, code

    class PilotGuard(Guard):
        def check(self, launch=False, child=0):
            super().check(launch, child)
            stages.check_swap("paired-decode", initial_swap, self.low, self.log)
            self.log["swap_fall_mib"] = initial_swap - self.low
            if "disk_gib" in limits:
                free = shutil.disk_usage(ROOT).free / 1024**3
                self.log["minimum_disk_gib"] = min(free, self.log.get("minimum_disk_gib", free))
                require(free >= 2, "disk_headroom")
            if launch and time.monotonic() - self.start >= 5:
                require(stages.inspect_bounded([]) == {}, "controller")
                self.log.update(controller_count=0, controller_rss_kib={})
                stages.bound_worker(self, seconds, time.monotonic())

    watch = PilotGuard({"schema": limits}, args.pin, checkpoint(Path(__file__)))
    initial_swap = watch.low
    folder = WORK / "checks" / args.pin / args.stage
    require(folder.resolve() == folder, "output_redirect")
    folder.mkdir(parents=True)
    output = folder / "run.log"
    watch.log.update(stage=args.stage, limits=limits, previous=args.prior_receipt)
    command = [sys.executable, "-B", "-u"]
    if args.stage == CHECK:
        command.extend(["-S", "-m", "unittest", "-f", MODULE + "test_pilot", MODULE + "test_dispatch",
                        MODULE + "test_slim_pilot"])
    else:
        os.environ[WORKER] = str(os.getpid())
        command.extend(["-m", MODULE + "slim_pilot_stage", *sys.argv[1:], "--worker"])
    try:
        supervise(watch, command, output)
        registration(args)
        require(output.stat().st_size <= 8192, "report_size")
        content = output.read_bytes()
        if args.stage == CHECK:
            require(f"Ran {TESTS} tests in ".encode() in content and content.strip().endswith(b"\nOK"), "tests")
            watch.log["report"] = {"tests": TESTS}
        else:
            result = json.loads(content, object_pairs_hook=weight_header.unique)
            slim_pilot.validate(result, payload[1], payload[2])
            watch.log["report"] = result
        watch.check()
        watch.log["ok"] = True
    except Exception as exc:
        watch.log["stop"] = str(exc) if isinstance(exc, Rejected) else code(exc)
        if output.is_file() and output.stat().st_size < 128:
            match = re.fullmatch(rb'\{"rejected":"([a-zA-Z_0-9]+)"\}\s*', output.read_bytes())
            if match:
                watch.log["failure"] = match[1].decode()
    watch.log["end_utc"] = now()
    if output.is_file():
        watch.log["output_sha256"] = checkpoint(output)
    key = seal(folder / "receipt.json", "guard", watch.log)
    show({"receipt": key, **watch.log})
    return int(not watch.log["ok"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=BOUNDS)
    parser.add_argument("--record", required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--prior-receipt")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    try:
        return run(args)
    except (Exception, SystemExit) as exc:
        show({"rejected": failure(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
