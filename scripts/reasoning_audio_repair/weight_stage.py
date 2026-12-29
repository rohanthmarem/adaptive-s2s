from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from . import stages, weight_header
from .common import CONFIG, ROOT, WORK, Rejected, checkpoint, now, offline, require, seal, show
from .guard import git_blob, supervise, window


CHECK = "check-weight"
RUN = "weight"
CAP = 150
TESTS = 12


def registration(name, pin, stage, previous):
    require(re.fullmatch(r"weight_slots[a-z0-9_]*", name) and re.fullmatch(r"[a-f0-9]{40}", pin), "registry_name")
    path = CONFIG.with_name(name + ".json")
    require(path.resolve() == path and git_blob(path) == pin, "weight_registry")
    data = json.loads(path.read_bytes())
    require(data["study"] == "P30" and data["tests"] == TESTS and set(data["windows"]) == {CHECK, RUN}
            and data["limits"]["combined_mib"] == CAP and data["limits"]["minimum_gib"] == {"launch": 9, "live": 7}
            and data["limits"]["swap_rule"] == "zero_rise_from_running_minimum"
            and data["controller_policy"] == "per_group_absent_or_exact_sleeping_zero_cpu"
            and data["predicate_blob"] == weight_header.PREDICATE_BLOB, "weight_scope")
    for name, digest in data["files"].items():
        source = ROOT / name
        require(source.resolve() == source and source.is_relative_to(ROOT)
                and source.stat().st_size <= 2**20 and git_blob(source) == digest, "source_pin")
    if stage == RUN:
        proof = data["synthetic"]
        old = CONFIG.with_name("weight_slots_synthetic.json")
        require(old.resolve() == old and git_blob(old) == proof["pin"] and proof["receipt"] == previous,
                "fixture_registry")
        baseline = json.loads(old.read_bytes())
        supervisor = Path(__file__).resolve().relative_to(ROOT).as_posix()
        require(baseline["files"] | {supervisor: data["files"][supervisor]} == data["files"]
                and data["controllers"] == baseline["controllers"] and data["controllers_must_be_absent"] is True
                and data["header_held"] is False and data["access"] == baseline["access"]
                and data["header_minimum_gib"] == baseline["check_minimum_gib"] == {"launch": 7, "live": 5.5},
                "fixture_diff")
        evidence = stages.guard_receipt(CHECK, proof["pin"], previous)
        require(evidence == {k: v for k, v in proof.items() if k != "receipt"}
                and evidence["report"] == {"tests": TESTS}
                and evidence["freeze"] == "c9f3cfa3ee85e14e8c8ef8ab601c5b57cd79c7570ca9f831d2859c711797abaf"
                and evidence["max_pressure"] == 1 and evidence["growth_mib"] == evidence["new_swapouts"] == 0
                and evidence["peak_mib"] <= CAP, "weight_tests")
    else:
        require(previous is None, "unexpected_parent")
    return data


def arguments(stage):
    if stage == CHECK:
        return ["-S", "-m", "unittest", "-f", "scripts.reasoning_audio_repair.test_weight_header"]
    require(stage == RUN, "stage")
    return ["-S", "-m", "scripts.reasoning_audio_repair.weight_header"]


def aggregate(stage, path):
    require(path.stat().st_size <= 8192, "report_length")
    raw = path.read_bytes()
    if stage == CHECK:
        require(f"Ran {TESTS} tests in ".encode() in raw and raw.strip().endswith(b"\nOK"), "weight_tests")
        return {"tests": TESTS}
    result = json.loads(raw, object_pairs_hook=weight_header.unique)
    weight_header.validate(result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=[CHECK, RUN])
    parser.add_argument("--record", required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--prior-receipt")
    args = parser.parse_args()
    data = registration(args.record, args.pin, args.stage, args.prior_receipt)
    limits = window(*data["windows"][args.stage], CAP)
    if args.stage == CHECK and "check_minimum_gib" in data:
        require(data["check_minimum_gib"] == {"launch": 7, "live": 5.5}, "synthetic_admission")
        limits["minimum_gib"] = data["check_minimum_gib"]
    if args.stage == RUN:
        limits["minimum_gib"] = data["header_minimum_gib"]
    os.umask(0o077)
    env = {k: os.environ[k] for k in ("LANG", "LC_ALL", "PATH", "TZ", "TMPDIR") if k in os.environ}
    os.environ.clear()
    os.environ.update(env)
    offline()
    if args.stage == RUN:
        os.environ["P30_HEADER_SUPERVISOR"] = str(os.getpid())
    sys.path.insert(0, str(ROOT / "scripts"))
    from scripts.reasoning_styletalk_stage import Guard, code

    class WeightGuard(Guard):
        def check(self, launch=False, child=0):
            super().check(launch, child)
            require(self.log["growth_mib"] == self.log["new_swapouts"] == 0, "swap")
            if launch and time.monotonic() - self.start >= 5:
                readings = stages.inspect_bounded(data["controllers"])
                require(args.stage != RUN or not readings, "controllers_present")
                self.log.update(controller_count=len(readings), controller_rss_kib=readings)
            if not launch:
                limits_kib = {str(item["pid"]): item["max_rss_kib"] for item in data["controllers"]}
                readings = self.log["controller_rss_kib"]
                for key in readings:
                    try:
                        current = self.usage(int(key)).resident_bytes
                    except ProcessLookupError:
                        continue
                    require(current <= limits_kib[key] * 1024, "controller_rss")
                    readings[key] = max(readings[key], (current + 1023) // 1024)

    watch = WeightGuard({"schema": limits}, args.pin, checkpoint(Path(__file__)))
    folder = WORK / "checks" / args.pin / args.stage
    require(folder.resolve() == folder, "output_redirect")
    folder.mkdir(parents=True)
    output = folder / "run.log"
    watch.log.update(stage=args.stage, limits=limits, previous=args.prior_receipt)
    try:
        supervise(watch, [sys.executable, "-B", "-u", *arguments(args.stage)], output)
        registration(args.record, args.pin, args.stage, args.prior_receipt)
        watch.log["report"] = aggregate(args.stage, output)
        watch.check()
        watch.log["ok"] = True
    except Exception as exc:
        watch.log["stop"] = str(exc) if isinstance(exc, Rejected) else code(exc)
        if args.stage == RUN and output.is_file() and output.stat().st_size < 128:
            match = re.fullmatch(rb'\{"rejected":"([a-zA-Z_0-9]+)"\}\s*', output.read_bytes())
            if match:
                watch.log["failure"] = match[1].decode()
    watch.log["end_utc"] = now()
    if output.is_file():
        watch.log["output_sha256"] = checkpoint(output)
    key = seal(folder / "receipt.json", "guard", watch.log)
    show({"receipt": key, **watch.log})
    return int(not watch.log["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
