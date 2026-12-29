from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

from . import apple_runtime, paired, slim_cap as policy, slim_pilot, slim_pilot_stage as prior
from . import slim_stage, stages, weight_header
from .common import CONFIG, PLAN, ROOT, WORK, Rejected, check_id, checkpoint, now, offline, require, seal, show
from .guard import supervise, window
from .measure_asr import silent_runtime


CHECK, PILOT = policy.CHECK, policy.PILOT
WORKER = "P30_CAP_PILOT_OWNER"
HISTORY = {
    "slim_pilot_design": "fe4f90843f7f3da4873b0282aeae4f857ea85fac",
    "slim_pilot_slot_fixtures_132400": "b1aa4f95d86b2cbba8b353828442505a3800a4d8",
    "slim_pilot_fixtures_132400": "fa0604b33824b05af8231319be46b9a66bc677d8",
    "slim_pilot_status_stop_133630": "d19adae14ac6b3887f288c80187aee864b70287b",
}


def sources(digest):
    amendment = slim_stage.pinned(CONFIG.with_name("slim_pilot_cap.json"), digest)
    directory = Path(__file__).resolve().parent.relative_to(ROOT)
    names = {"slim_cap.py", "slim_cap_stage.py", "test_slim_cap.py"}
    require(amendment["study"] == "P30" and amendment["inherited"] == HISTORY
            and set(amendment["files"]) == {str(directory / name) for name in names}
            and amendment["bounds"] == {stage: policy.limits(stage) for stage in policy.BOUNDS}
            and amendment["minimum_status_gib"] == policy.limits(PILOT)["minimum_gib"]["launch"]
            and amendment["tests"] == policy.TESTS and amendment["modules"] == list(policy.SYNTHETIC)
            and amendment["cache_between_prompts"] is PLAN["decoder"]["cache_between_prompts"] is False,
            "cap_scope")
    apple_runtime.source_pins(ROOT, amendment["files"])
    base, slot, result, refusal = [
        slim_stage.pinned(CONFIG.with_name(name + ".json"), key) for name, key in HISTORY.items()
    ]
    prior.sources(base)
    prior.constraints(CHECK, slot, base)
    require(slot["design"] == refusal["design"] == result["registered_design"] == HISTORY["slim_pilot_design"]
            and refusal["fixture"]["pin"] == result["slot"]["pin"] == HISTORY["slim_pilot_slot_fixtures_132400"]
            and refusal["fixture"]["result"] == HISTORY["slim_pilot_fixtures_132400"]
            and refusal["fixture"]["receipt"] == result["guard"]["receipt"]
            and refusal["prompts"] == base["prompts"] and refusal["parity"] == base["parity"]
            and refusal["expected"] == base["bounds"][PILOT] and refusal["status_stop"] == "available"
            and refusal["passed"] is False and refusal["pool_calls"] == refusal["model_loads"] == 0
            and refusal["generation_requests"] == refusal["data_reads"] == 0 and refusal["registered_slot"] is None
            and base["bounds"][CHECK] == policy.limits(CHECK), "cap_history")
    return base


def registry(name, digest, stage, current=None):
    require(name.startswith("slim_pilot_slot_cap_"), "cap_slot")
    record = prior.spec(name, digest)
    require(record["study"] == "P30" and record["stage"] == stage, "cap_stage")
    policy.admission(record, current)
    return record


def fixtures(record, digest, receipt):
    guard = stages.guard_receipt(CHECK, digest, check_id(receipt))
    require(guard["freeze"] == checkpoint(Path(__file__)) and guard["previous"] is None
            and guard["report"] == {"tests": policy.TESTS} and guard["worker_seconds"] == 25
            and guard["max_pressure"] == 1 and guard["peak_mib"] <= 150
            and guard["controller_count"] == guard["growth_mib"] == guard["new_swapouts"] == 0
            and guard["controller_rss_kib"] == {} and guard["limits"]["combined_mib"] == 150
            and guard["limits"]["minimum_gib"] == record["limits"]["minimum_gib"], "cap_fixtures")


def inputs(base):
    link = base["prompts"]
    archive = stages.registered(prior.ORIGINAL, base["original"], "paired-decode", link["receipt"])
    stages.registered(link["record"], link["pin"], "paired-prompts", archive["tests_receipt"])
    source = paired.check_prior(archive)["acceptance"]
    values = source["prepared"], source["asr_pilot"]["asr"], source["asr_completion"]["asr"]
    report = stages.guard_receipt("paired-prompts", link["pin"], link["receipt"])["report"]
    paired.validate_prompt(report)
    require(report["pin"] == link["gate"] and report["tasks"] == link["dialogues"] == 6
            and report["clips"] == link["clips"] == 19 and report["eligible"] == link["requests"] == 24
            and report["total_tokens"] == 5340 and report["overflow"] == 0, "changed_pilot")
    return values, report


def registration(args, current=None):
    record = registry(args.record, args.pin, args.stage, current)
    base = sources(record["design"])
    if args.stage == CHECK:
        require(args.prior_receipt is None and not args.worker, "unexpected_worker")
        return record, None
    entry = record["previous"]
    require(entry["stage"] == CHECK and entry["receipt"] == args.prior_receipt, "fixture_link")
    previous = registry(entry["record"], entry["pin"], CHECK)
    require(previous["design"] == record["design"], "fixture_revision")
    fixtures(previous, entry["pin"], args.prior_receipt)
    reference, runtime = prior.comparison(base)
    values, prompts = inputs(base)
    return record, (values, prompts, reference, runtime)


def supervisor_limits(record):
    policy.admission(record)
    settings = record["limits"]
    bounds = window(*record["window"], settings["combined_mib"])
    bounds["minimum_gib"] = settings["minimum_gib"]
    if record["stage"] == PILOT:
        bounds["disk_gib"] = {"launch": 2, "live": 2}
    return bounds, settings["worker_seconds"]


def run(args):
    if args.worker:
        require(args.stage == PILOT and os.environ.get(WORKER) == str(os.getppid()), "supervisor")
        with silent_runtime():
            record, payload = registration(args)
            start, stop = map(prior.utc, record["window"])
            require(start <= time.time() < stop - 2, "worker_window")
            values, prompts, reference, runtime = payload
            with apple_runtime.bound(runtime):
                result = slim_pilot.run(values, prompts, reference)
        show(result)
        return 0

    record, payload = registration(args, time.time())
    limits, seconds = supervisor_limits(record)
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
        command.extend(["-S", "-m", "unittest", "-f", *(prior.MODULE + name for name in policy.SYNTHETIC)])
    else:
        os.environ[WORKER] = str(os.getpid())
        command.extend(["-m", prior.MODULE + "slim_cap_stage", *sys.argv[1:], "--worker"])
    try:
        supervise(watch, command, output)
        registration(args)
        require(output.stat().st_size <= 8192, "report_size")
        content = output.read_bytes()
        if args.stage == CHECK:
            require(f"Ran {policy.TESTS} tests in ".encode() in content and content.strip().endswith(b"\nOK"), "tests")
            watch.log["report"] = {"tests": policy.TESTS}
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
    parser.add_argument("stage", choices=(*policy.BOUNDS, "status"))
    parser.add_argument("--record", required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--prior-receipt")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--window", nargs=2)
    args = parser.parse_args()
    try:
        if args.stage == "status":
            require(args.window and not args.worker, "status_only")
            record = registry(args.record, args.pin, CHECK)
            sources(record["design"])
            fixtures(record, args.pin, args.prior_receipt)
            result = policy.status(record["design"], args.prior_receipt, args.window)
            show(result)
            return int(not result["status"]["ready"])
        require(args.window is None, "unexpected_window")
        return run(args)
    except (Exception, SystemExit) as exc:
        show({"rejected": prior.failure(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
