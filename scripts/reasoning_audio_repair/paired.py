from __future__ import annotations

import argparse
import json
import math
import re

from . import pilot_generation, pilot_inputs
from .common import CONFIG, ROOT, WORK, Rejected, check_id, load, offline, require, show
from .guard import git_blob
from .measure_asr import silent_runtime
from .timing_checks import number


DESIGN = CONFIG.with_name("paired_pilot.json")
HEADROOM = CONFIG.with_name("paired_headroom.json")


def verified_json(path, digest):
    require(path.resolve() == path and git_blob(path) == digest, "changed_registry")
    return json.loads(path.read_bytes())


def check_amendment(record, prior_files):
    files = record["files"]
    name = str(HEADROOM.relative_to(ROOT))
    amendment = verified_json(HEADROOM, files[name])
    for path, digest in amendment["files"].items():
        source = ROOT / path
        require(source.parent == CONFIG.parent and source.resolve() == source
                and git_blob(source) == digest, "admission_history")
    changes = amendment["changes"]
    updated = {"scripts/reasoning_audio_repair/" + item for item in ("paired.py", "stages.py", "test_dispatch.py")}
    require(amendment["fixtures"] == record["fixtures"]
            and set(changes["permitted_replacements"]) == updated
            and changes["prompt_minimum_gib"] == {"launch": 8, "live": 7}
            and changes["prompt_status_minimum_gib"] == 8, "headroom_amendment")
    require(set(files) == set(prior_files) | {name}
            and all(files[key] == digest for key, digest in prior_files.items() if key not in updated),
            "dispatch_drift")


def check_prior(record):
    from .resume import check_result
    from .stages import guard_receipt, resume_binding

    plan = verified_json(DESIGN, record["files"][str(DESIGN.relative_to(ROOT))])
    sources = plan["acceptance"]
    full = sources["asr_completion"]
    registry = verified_json(CONFIG.with_name("resume_slot.json"), full["registry"])
    evidence = guard_receipt("resume-asr", full["registry"], full["receipt"])
    checks = guard_receipt("check-resume", registry["previous"]["pin"], registry["tests_receipt"])
    require(checks["report"] == {"tests": 14} and evidence["previous"] == registry["tests_receipt"]
            and evidence["freeze"] == checks["freeze"], "completion_test")
    prepared, pilot, prefix = resume_binding(registry)
    report = evidence["report"]
    check_result(report, prepared, pilot, prefix)
    require(prepared["pin"] == sources["prepared"] and registry["preparation"] == sources["preparation"]
            and registry["pilot"] == sources["asr_pilot"] and pilot["pin"] == sources["asr_pilot"]["asr"]
            and report["pin"] == full["asr"] and report["prefix"] == full["prefix"]
            and report["unique_clips"] == full["completed_clips"] == 600, "input_history")
    fixtures = record["fixtures"]
    first = verified_json(CONFIG.with_name("paired_check.json"), fixtures["registry"])
    folder = WORK / "checks" / fixtures["registry"] / "check-paired"
    require(folder.resolve() == folder, "fixture_folder")
    proof = load(folder / "receipt.json", "guard", check_id(fixtures["receipt"]))
    require(proof["pin"] == fixtures["registry"] and proof["stage"] == "check-paired"
            and proof["ok"] is False and proof["stop"] == "available" and proof["samples"] == 1
            and "output_sha256" not in proof and first["tests"] == 17, "prior_admission")
    dispatch = verified_json(CONFIG.with_name("dispatch_check.json"), fixtures["dispatch"])
    completed = guard_receipt("check-dispatch", fixtures["dispatch"], fixtures["passed"])
    require(dispatch["tests"] == completed["report"]["tests"] == 22, "dispatch_tests")
    check_amendment(record, dispatch["files"])
    for origin in (first, registry):
        require(all(record["files"].get(k) == v for k, v in origin["files"].items()
                    if k != "scripts/reasoning_audio_repair/stages.py"), "generation_source_drift")
    return plan


def summary(stats, count):
    fields = {"count", "mean", "p50", "p95", "max"} if count else {"count"}
    require(set(stats) == fields and stats["count"] == count and all(number(v) for v in stats.values()),
            "timing_fields")
    if count:
        require(0 < stats["p50"] <= stats["p95"] <= stats["max"] and 0 < stats["mean"] <= stats["max"],
                "invalid_quantile")


def validate_prompt(report, tasks=6, turns=19):
    fields = {"tasks", "clips", "requests", "total_tokens", "eligible", "overflow", "maximum_new_tokens",
              "tokenizer_ns", "total_ns"}
    require(set(report) == {"pin", "lengths", *fields}
            and all(type(report[key]) is int and report[key] >= 0 for key in fields), "prompt_fields")
    check_id(report["pin"])
    count = tasks * 4
    summary(report["lengths"], count)
    require(report["tasks"] == tasks and report["clips"] == turns and report["requests"] == count
            and report["eligible"] + report["overflow"] == count
            and report["eligible"] * 256 == report["maximum_new_tokens"]
            and report["lengths"]["mean"] == report["total_tokens"] / count
            and (report["lengths"]["max"] > 8192) == bool(report["overflow"])
            and report["total_ns"] > report["tokenizer_ns"] > 0, "prompt_totals")


def validate_pilot(report, prompts):
    fields = {"requests", "tokens", "input_ns", "load_ns", "total_ns", "metal_peak_bytes"}
    require(set(report) == {"pin", "prompt_receipt", "cost", "request_ms", *fields}
            and all(type(report[k]) is int and report[k] >= 0 for k in fields), "generation_fields")
    check_id(report["pin"])
    count = prompts["eligible"]
    costs = report["cost"]
    require(set(costs) == {"requests", "timed", "prompt_tokens", "generated_including_stop", "engine_first_ms",
                           "engine_total_ms", "engine_seconds", "subsequent_tokens_s"}
            and report["prompt_receipt"] == prompts["pin"]
            and report["requests"] == costs["requests"] == prompts["requests"]
            and costs["prompt_tokens"] == prompts["lengths"] and costs["timed"] == count, "generation_join")
    summary(report["request_ms"], count)
    for key in ("engine_first_ms", "engine_total_ms", "generated_including_stop"):
        summary(costs[key], count)
    seconds = costs["engine_seconds"]
    throughput = costs["subsequent_tokens_s"]
    require(number(seconds) and (throughput is None or number(throughput))
            and count <= report["tokens"] <= prompts["maximum_new_tokens"]
            and min(report["input_ns"], report["load_ns"], report["metal_peak_bytes"]) > 0, "generation_totals")
    measured = (report["total_ns"] - report["input_ns"] - report["load_ns"]) / 1e9
    if count:
        require(costs["generated_including_stop"]["mean"] == report["tokens"] / count
                and costs["generated_including_stop"]["max"] <= 256
                and math.isclose(costs["engine_total_ms"]["mean"] * count / 1000, seconds)
                and costs["engine_first_ms"]["mean"] <= costs["engine_total_ms"]["mean"]
                and 0 < seconds <= report["request_ms"]["mean"] * count / 1000 <= measured
                and (report["tokens"] == count or throughput and throughput > 0), "generation_timing")
    else:
        require(throughput is None and seconds == 0 and measured > 0, "overflow_clock")


def readiness(record):
    plan = check_prior(record)
    status = record["status"]
    host = status["host"]
    launch = 12 if record["stage"] == "paired-decode" else 8
    require(record["limits"]["minimum_gib"] == {"launch": launch, "live": 7}
            and status["checked"] is True and status["ready"] is True
            and status["exit_code"] == 0 and status["allocation"] is False
            and host["pressure"] == 1 and host["new_swapouts"] == 0 and host["swap_change_mib"] <= 0
            and host["growth_mib"] == 0 and host["minimum_gib"] >= launch, "stage_status")
    src = plan["acceptance"]
    return src["prepared"], src["asr_pilot"]["asr"], src["asr_completion"]["asr"]


def main():
    from .stages import guard_receipt

    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["paired-prompts", "paired-decode"], required=True)
    parser.add_argument("--registry", required=True)
    args = parser.parse_args()
    offline()
    with silent_runtime():
        registry = CONFIG.with_name(args.stage.replace("-", "_") + ".json")
        record = verified_json(registry, args.registry)
        require(record["stage"] == args.stage, "stage_identity")
        values = readiness(record)
        if args.stage == "paired-prompts":
            result = pilot_inputs.run(*values)
            validate_prompt(result)
        else:
            entry = record["previous"]
            receipt = guard_receipt("paired-prompts", entry["pin"], record["prompt_receipt"])
            prompts = receipt["report"]
            validate_prompt(prompts)
            result = pilot_generation.run(*values, prompts["pin"])
            validate_pilot(result, prompts)
    show(result)


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        reason = str(error) if isinstance(error, Rejected) else type(error).__name__
        show({"rejected": reason if re.fullmatch("[A-Za-z0-9_]+", reason) else "unclassified"})
        raise SystemExit(1) from None
