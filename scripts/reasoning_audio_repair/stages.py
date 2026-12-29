from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .common import CONFIG, ROOT, SOURCE, WORK, Rejected, check_id, checkpoint, load, now, offline, require, seal, sha, show
from .guard import git_blob, supervise, window


STEPS = {"check-inputs": 550, "transfer": 150, "census": 200, "headers": 550,
         "check-riff": 150, "riff": 550, "check-pcm": 550, "prepare-pcm": 550,
         "check-presence": 150, "presence": 150, "check-history": 550, "template": 1150, "prepare-history": 550,
         "check-timing": 150, "pilot-asr": 1850, "check-complete": 150, "complete-asr": 1850,
         "check-prefix": 150, "prefix": 150, "check-resume": 150, "resume-asr": 1850, "check-paired": 150,
         "check-dispatch": 150, "check-headroom": 150, "paired-prompts": 1150, "paired-decode": 5120}
PREVIOUS = {"transfer": "check-inputs", "census": "transfer", "headers": "census",
            "riff": "check-riff", "prepare-pcm": "check-pcm", "presence": "check-presence",
            "template": "check-history", "prepare-history": "template", "pilot-asr": "check-timing",
            "complete-asr": "check-complete", "prefix": "check-prefix", "resume-asr": "check-resume",
            "paired-prompts": "check-headroom", "paired-decode": "paired-prompts"}
TESTS = ("test_transfer", "test_inputs", "test_grading", "test_archive")
MODULE = "scripts.reasoning_audio_repair."
PAIRED = ("check-paired", "check-dispatch", "check-headroom", "paired-prompts", "paired-decode")


def check_controllers(lines, expected, *, idle_or_absent=False, independent=False):
    require(not independent or idle_or_absent, "controller_policy")
    allowed = {item["pid"]: item for item in expected}
    require(len(allowed) == len(expected), "duplicate_controller")
    groups = {item["group"] for item in expected}
    seen = set()
    command_index = 5 if idle_or_absent else 4
    for line in lines:
        fields = line.strip().split(None, command_index)
        if len(fields) < 4:
            require(not fields or not fields[0].isdigit() or int(fields[0]) not in allowed, "controller_fields")
            continue
        pid, parent, group, state = fields[:4]
        command = fields[command_index] if len(fields) > command_index else ""
        pid = int(pid)
        args = command.split()
        names = [Path(word).name for word in args[:4]]
        remote = ("colab-pool" in names and "run" in args
                  or "colab" in names and "exec" in args
                  or "--launch" in args and any(word.startswith("scripts.run_v6_") for word in args))
        if pid not in allowed:
            require(not remote and int(parent) not in allowed and int(group) not in groups, "unknown_controller")
            continue
        item = allowed[pid]
        if idle_or_absent:
            require(len(fields) == 6 and re.fullmatch(r"0+(?:[.,]0+)?", fields[4]), "controller_cpu")
        require(pid not in seen and state.startswith(("S", "I")), "active_controller")
        require(int(parent) == item["parent"] and int(group) == item["group"], "changed_controller_chain")
        body = command.encode()
        require(len(body) == item["bytes"] and sha(body) == item["sha256"], "changed_controller_identity")
        seen.add(pid)
    if independent:
        present = {allowed[pid]["group"] for pid in seen}
        require(seen == {pid for pid, item in allowed.items() if item["group"] in present}, "partial_controller")
    else:
        require(seen == set(allowed) or (idle_or_absent and not seen), "missing_controller")
    return len(seen)


def inspect_controllers(expected, *, idle_or_absent=False, independent=False):
    columns = "pid=,ppid=,pgid=,stat=," + ("pcpu=," if idle_or_absent else "") + "command="
    raw = subprocess.run(["/bin/ps", "-axww", "-o", columns], capture_output=True,
                         stdin=subprocess.DEVNULL, timeout=1, check=True).stdout
    require(raw.strip(), "empty_process_table")
    return check_controllers(raw.decode(errors="replace").splitlines(), expected,
                             idle_or_absent=idle_or_absent, independent=independent)


def bounded_controllers(lines, expected):
    allowed = {item["pid"]: item for item in expected}
    clean, readings = [], {}
    for line in lines:
        fields = line.strip().split(None, 6)
        if not fields:
            continue
        require(len(fields) >= 6 and fields[0].isdigit(), "controller_fields")
        pid = int(fields[0])
        if pid in allowed:
            require(fields[5].isdigit() and 0 < int(fields[5]) <= allowed[pid]["max_rss_kib"], "controller_rss")
            readings[str(pid)] = int(fields[5])
        clean.append(" ".join(fields[:5] + fields[6:]))
    count = check_controllers(clean, expected, idle_or_absent=True, independent=True)
    require(count == len(readings), "controller_count")
    return readings


def inspect_bounded(expected):
    raw = subprocess.run(["/bin/ps", "-axww", "-o", "pid=,ppid=,pgid=,stat=,pcpu=,rss=,command="],
                         capture_output=True, stdin=subprocess.DEVNULL, timeout=1, check=True).stdout
    require(raw.strip(), "empty_process_table")
    return bounded_controllers(raw.decode(errors="replace").splitlines(), expected)


def guard_receipt(stage, pin, key):
    require(re.fullmatch(r"[0-9a-f]{40}", pin), "previous_pin")
    receipt = WORK / "checks" / pin / stage / "receipt.json"
    require(receipt.resolve() == receipt, "previous_path")
    evidence = load(receipt, "guard", check_id(key))
    require(evidence["pin"] == pin and evidence["stage"] == stage and evidence["ok"], "prior_failure")
    return evidence


def input_history(record):
    chain = record["receipts"]
    evidence = {}
    for stage in ("check-footer", "footer", "check-inputs", "transfer", "census", "check-riff", "riff"):
        entry = chain[stage]
        evidence[stage] = guard_receipt(stage, entry["pin"], entry["receipt"])
    for before, after in (("check-inputs", "transfer"), ("transfer", "census"), ("check-riff", "riff")):
        require(evidence[after]["previous"] == chain[before]["receipt"], "broken_receipt_chain")
    require(chain["check-footer"]["pin"] == chain["footer"]["pin"], "footer_test")
    for stage, field in (("footer", "footer"), ("transfer", "source"), ("census", "index"), ("riff", "bounds")):
        require(evidence[stage]["report"]["pin"] == record[field], "changed_input")
    require(evidence["riff"]["report"]["counts"] == {"read": 600, "null": 336}, "changed_slots")


def bound_worker(watch, seconds, current):
    require(type(seconds) is int and seconds > 0, "invalid_worker_limit")
    if "worker_seconds" in watch.log:
        require(watch.log["worker_seconds"] == seconds, "changed_worker_limit")
        return
    require(current + seconds <= watch.stop, "worker_window")
    watch.stop = current + seconds
    watch.log["worker_seconds"] = seconds


def pilot_binding(record, prepared):
    from .timing_checks import check_pilot

    entry = record["pilot"]
    pilot = guard_receipt("pilot-asr", entry["pin"], entry["receipt"])
    spec = CONFIG.with_name("pilot_asr_slot.json")
    require(git_blob(spec) == entry["pin"], "pilot_registry")
    policy = json.loads(spec.read_bytes())
    require(policy["preparation"] == record["preparation"] and policy["prepared"] == record["prepared"]
            and pilot["report"]["pin"] == entry["asr"] and pilot["previous"] == policy["tests_receipt"],
            "pilot_binding")
    changed = {"scripts/reasoning_audio_repair/" + name + ".py"
               for name in ("stages", "measure_asr", "timing_checks", "test_timing")}
    original, current = policy["files"], record["files"]
    require(set(original) == set(current) and all(original[k] == current[k] for k in set(original) - changed),
            "pilot_drift")
    report = pilot["report"]
    check_pilot(report, prepared)
    forecast = report["forecast"]
    require(record["worker_seconds"] == forecast["reserved_s"]
            and record["retained_clips"] == report["unique_clips"]
            and record["remaining_clips"] == forecast["work"]["unique"]
            and record["status"]["ready"] is True, "pilot_budget")
    return report


def check_swap(stage, initial, low, log):
    if stage in ("check-prefix", "prefix", "check-resume", "resume-asr", *PAIRED):
        require(low <= initial and log["growth_mib"] == 0 and log["new_swapouts"] == 0, "swap_increased")
    else:
        require(low == initial, "swap_changed")


def prefix_binding(record):
    source = CONFIG.with_name("complete_asr_slot.json")
    stopped = record["stopped"]
    require(git_blob(source) == stopped["pin"], "stopped_registry")
    origin = json.loads(source.read_bytes())
    for field in ("preparation", "pilot", "prepared"):
        require(record[field] == origin[field], "prefix_source")
    files = record["files"]
    require(set(files) == set(origin["files"]) | {"scripts/reasoning_audio_repair/prefix.py",
                                                    "scripts/reasoning_audio_repair/test_prefix.py"}
            and all(files[k] == v for k, v in origin["files"].items()
                    if k != "scripts/reasoning_audio_repair/stages.py"), "prefix_drift")
    receipt = WORK / "checks" / stopped["pin"] / "complete-asr" / "receipt.json"
    require(receipt.resolve() == receipt, "stopped_path")
    log = load(receipt, "guard", check_id(stopped["receipt"]))
    require(log["pin"] == stopped["pin"] and log["stage"] == "complete-asr" and log["ok"] is False
            and log["previous"] == origin["tests_receipt"] and log["stop"] == "swap_changed"
            and log["growth_mib"] == log["new_swapouts"] == 0 and log["output_sha256"] == sha(b""),
            "unexpected_stop")
    checks = guard_receipt("check-complete", origin["previous"]["pin"], origin["tests_receipt"])
    require(checks["report"] == {"tests": 27} and checks["freeze"] == log["freeze"], "missing_full_tests")
    entry = record["preparation"]
    evidence = guard_receipt("prepare-history", entry["pin"], entry["receipt"])
    prepared = evidence["report"]
    require(prepared["pin"] == record["prepared"] and evidence["previous"] == entry["template_receipt"],
            "wrong_preparation")
    return pilot_binding(origin, prepared)


def resume_binding(record):
    from .prefix import check_prefix

    entry = record["prefix"]
    path = CONFIG.with_name("prefix_slot.json")
    require(git_blob(path) == entry["pin"], "prefix_registry")
    origin = json.loads(path.read_bytes())
    require(all(origin[key] == record[key] for key in ("preparation", "pilot", "prepared", "stopped")),
            "prefix_source")
    files = record["files"]
    additions = {"scripts/reasoning_audio_repair/" + name + ".py" for name in ("resume", "test_resume")}
    require(set(files) == set(origin["files"]) | additions
            and all(files[k] == v for k, v in origin["files"].items()
                    if k != "scripts/reasoning_audio_repair/stages.py"), "resume_drift")
    pilot = prefix_binding(origin)
    prior = guard_receipt("prefix", entry["pin"], entry["receipt"])
    proof = guard_receipt("check-prefix", origin["previous"]["pin"], origin["tests_receipt"])
    require(prior["previous"] == origin["tests_receipt"] and prior["freeze"] == proof["freeze"]
            and proof["report"] == {"tests": 19}, "prefix_evidence")
    frozen = prior["report"]
    check_prefix(frozen, pilot)
    require(frozen["pin"] == entry["commitment"]
            and frozen["pilot"]["work"]["unique"] == record["pilot_clips"] == 19
            and frozen["partial"]["work"]["unique"] == record["partial_clips"] == 160
            and frozen["pending"]["unique"] == record["pending_clips"] == 421, "unexpected_prefix")
    require(record["worker_seconds"] == 1800 and record["charged_seconds"] == 368
            and record["worker_seconds"] + record["charged_seconds"] <= pilot["forecast"]["reserved_s"],
            "remaining_budget")
    status = record["status"]
    require(status["ready"] is True and status["exit_code"] == 0 and status["allocation"] is False
            and status["host"]["pressure"] == 1 and status["host"]["minimum_gib"] >= 9
            and status["host"]["new_swapouts"] == 0 and status["host"]["swap_change_mib"] <= 0,
            "resume_status")
    preparation = record["preparation"]
    prepared = guard_receipt("prepare-history", preparation["pin"], preparation["receipt"])["report"]
    return prepared, pilot, frozen


def registered(name, digest, stage, receipt_pin):
    require(re.fullmatch(r"[a-z0-9_]{1,64}", name), "slot_name")
    path = CONFIG.with_name(name + ".json")
    require(path.resolve() == path and git_blob(path) == digest, "slot_changed")
    record = json.loads(path.read_bytes())
    require(record["stage"] == stage and record["study"] == "P30" and record["files"], "slot_scope")
    for file, key in record["files"].items():
        source = ROOT / file
        require(source.resolve() == source and source.is_relative_to(ROOT) and git_blob(source) == key,
                "source_changed")
    if stage in ("check-history", "template", "prepare-history", "check-timing", "pilot-asr", "check-complete",
                 "complete-asr", "check-prefix", "prefix", "check-resume", "resume-asr", *PAIRED):
        require(type(record.get("controllers")) is list, "controller_policy")
    if stage in ("check-timing", "pilot-asr", "check-complete", "complete-asr"):
        require(record.get("controller_policy") == "all_absent_or_exact_sleeping_zero_cpu", "controller_policy")
    if stage in ("check-prefix", "prefix", "check-resume", "resume-asr", *PAIRED):
        require(record.get("controller_policy") == "per_group_absent_or_exact_sleeping_zero_cpu", "controller_policy")
        require(record["limits"]["swap_rule"] == "zero_rise_from_running_minimum", "swap_rule")
    if stage in PREVIOUS:
        parent = record["previous"]
        previous = PREVIOUS[stage]
        require(parent["stage"] == previous, "previous_stage")
        evidence = guard_receipt(previous, parent["pin"], receipt_pin)
        if previous in ("check-riff", "check-pcm", "check-presence", "check-history", "check-timing",
                        "check-complete", "check-prefix", "check-resume", "check-dispatch", "check-headroom"):
            spec = CONFIG.with_name("history_digest_check.json" if previous == "check-history"
                                    else previous[6:] + "_check.json")
            tests = json.loads(spec.read_bytes())
            require(git_blob(spec) == parent["pin"] and tests["files"] == record["files"]
                    and tests["tests"] == evidence["report"]["tests"], "missing_checks")
        if stage in ("paired-prompts", "paired-decode"):
            from .paired import readiness, validate_prompt

            readiness(record)
            if previous == "check-headroom":
                require(record["tests_receipt"] == receipt_pin, "dispatch_receipt")
            else:
                spec = CONFIG.with_name("paired_prompts.json")
                registry = json.loads(spec.read_bytes())
                require(git_blob(spec) == parent["pin"] and registry["files"] == record["files"]
                        and registry["fixtures"] == record["fixtures"] and registry["tests_receipt"] == evidence["previous"]
                        and record["prompt_receipt"] == receipt_pin and record["worker_seconds"] == 300,
                        "prompt_history")
                validate_prompt(evidence["report"])
        if previous == "check-resume":
            require(record["tests_receipt"] == receipt_pin, "resume_tests")
            resume_binding(record)
        if previous == "check-prefix":
            require(record["tests_receipt"] == receipt_pin, "prefix_tests")
            prefix_binding(record)
        if previous in ("check-pcm", "check-presence"):
            input_history(record)
        if previous in ("check-timing", "check-complete"):
            original = record["preparation"]
            preparation = guard_receipt("prepare-history", original["pin"], original["receipt"])
            spec = CONFIG.with_name("history_slot.json")
            require(git_blob(spec) == original["pin"] and preparation["report"]["pin"] == record["prepared"]
                    and preparation["previous"] == original["template_receipt"]
                    and receipt_pin == record["tests_receipt"], "wrong_preparation")
            changed = {"scripts/reasoning_audio_repair/recognition.py", "scripts/reasoning_audio_repair/stages.py"}
            if previous == "check-complete":
                pilot_binding(record, preparation["report"])
            require(all(record["files"].get(k) == v for k, v in json.loads(spec.read_bytes())["files"].items()
                        if k not in changed), "preparation_drift")
            require(record["status"]["exit_code"] == 0 and not record["status"]["allocation"], "offload_status")
        if previous == "template":
            input_history(record)
            spec = CONFIG.with_name("template_slot.json")
            config = json.loads(spec.read_bytes())
            require(git_blob(spec) == parent["pin"] and config["files"] == record["files"]
                    and evidence["previous"] == record["tests_receipt"], "template_binding")
            check = guard_receipt("check-history", config["previous"]["pin"], record["tests_receipt"])
            require(check["report"]["tests"] == record["test_count"], "missing_history_tests")
            prior = record["presence_receipt"]
            status = guard_receipt("presence", prior["pin"], prior["receipt"])
            require(status["report"]["pin"] == record["presence"]
                    and status["previous"] == record["presence_tests"], "history_binding")
            template = load(WORK / "template_check.json", "template", evidence["report"]["pin"])
            require(template == config["expected"], "template_result")
        if previous == "transfer":
            require(record["source"] == evidence["report"]["pin"], "missing_source")
        if previous == "census":
            require(record["index"] == evidence["report"]["pin"], "missing_index")
    return record


def arguments(record):
    stage = record["stage"]
    if stage in ("check-dispatch", "check-headroom"):
        return ["-S", "-m", "unittest", "-f", MODULE + "test_pilot", MODULE + "test_dispatch"]
    if stage in ("paired-prompts", "paired-decode"):
        path = CONFIG.with_name(stage.replace("-", "_") + ".json")
        return ["-m", MODULE + "paired", "--stage", stage, "--registry", git_blob(path)]
    if stage == "check-paired":
        return ["-S", "-m", "unittest", "-f", MODULE + "test_pilot"]
    if stage == "check-resume":
        return ["-S", "-m", "unittest", "-f", MODULE + "test_resume"]
    if stage == "check-prefix":
        return ["-S", "-m", "unittest", "-f", MODULE + "test_prefix"]
    if stage in ("check-timing", "check-complete"):
        return ["-S", "-m", "unittest", "-f", MODULE + "test_timing"]
    if stage in ("prefix", "resume-asr"):
        command = ["-S", "-m", MODULE + "prefix"] if stage == "prefix" else ["-m", MODULE + "resume"]
        roles = ("preparation", "pilot") if stage == "prefix" else ("preparation", "pilot", "prefix")
        for role in roles:
            command.extend(["--" + role + "-registry", record[role]["pin"],
                            "--" + role + "-receipt", check_id(record[role]["receipt"])])
        return command
    if stage in ("pilot-asr", "complete-asr"):
        entry = record["preparation"]
        command = ["-m", MODULE + "measure_asr", "--preparation-registry", entry["pin"],
                   "--preparation-receipt", check_id(entry["receipt"])]
        if stage == "complete-asr":
            pilot = record["pilot"]
            command.extend(["--pilot-registry", pilot["pin"], "--pilot-receipt", check_id(pilot["receipt"])])
        return command
    if stage == "check-history":
        units = ("test_history", "test_inputs", "test_pcm", "test_archive", "test_grading")
        return ["-m", "unittest", "-f", *[MODULE + unit for unit in units]]
    if stage == "template":
        return ["-m", MODULE + "template_check"]
    if stage == "check-presence":
        return ["-S", "-m", "unittest", "-f", MODULE + "test_presence"]
    if stage == "check-pcm":
        units = ("test_riff", "test_pcm", "test_inputs.IngestionTest.test_pcm_integrity")
        return ["-m", "unittest", "-f", *[MODULE + unit for unit in units]]
    if stage == "check-riff":
        return ["-S", "-m", "unittest", "-f", MODULE + "test_riff"]
    if stage == "check-inputs":
        return ["-m", "unittest", "-f", *[MODULE + unit for unit in TESTS]]
    footer = ["--footer-pin", check_id(record["footer"])]
    if stage == "transfer":
        result = ["-S", "-m", MODULE + "transfer", *footer]
        if "resume" in record:
            item = record["resume"]
            require(type(item["bytes"]) is int and 0 <= item["bytes"] <= SOURCE["bytes"], "invalid_offset")
            result.extend(["--offset", str(item["bytes"]), "--prefix-sha256", check_id(item["sha256"])])
        return result
    if stage in ("headers", "riff", "presence"):
        return ["-m", MODULE + stage, *footer, "--source-pin", check_id(record["source"]),
                "--index-pin", check_id(record["index"])]
    require(stage in ("census", "prepare-pcm", "prepare-history"), "unsupported_stage")
    action = "prepare" if stage in ("prepare-pcm", "prepare-history") else "census"
    command = ["-m", MODULE + "archive", action, *footer, "--source-pin", check_id(record["source"])]
    if stage in ("prepare-pcm", "prepare-history"):
        command.extend(["--index-pin", check_id(record["index"]), "--bounds-pin", check_id(record["bounds"])])
    if stage == "prepare-history":
        command.extend(["--presence-pin", check_id(record["presence"])])
    return command


def aggregate(record, output):
    require(output.stat().st_size < 65536, "oversized_report")
    raw = output.read_bytes()
    stage = record["stage"]
    if stage in ("check-inputs", "check-riff", "check-pcm", "check-presence", "check-history", "check-timing",
                 "check-complete", "check-prefix", "check-resume", "check-paired", "check-dispatch", "check-headroom"):
        count = record["tests"]
        require(f"Ran {count} tests in ".encode() in raw and raw.strip().endswith(b"\nOK"), "missing_tests")
        return {"tests": count}
    info = json.loads(raw)
    check_id(info["pin"])
    if stage == "transfer":
        require(set(info) == {"pin", "sha256", "bytes", "received", "stage_ns"}
                and info["sha256"] == SOURCE["sha256"] and info["bytes"] == SOURCE["bytes"]
                and info["received"] == SOURCE["bytes"] - record.get("resume", {}).get("bytes", 0)
                and type(info["stage_ns"]) is int, "bad_transfer")
    elif stage == "paired-prompts":
        from .paired import validate_prompt

        validate_prompt(info)
    elif stage == "paired-decode":
        from .paired import validate_pilot

        before = guard_receipt("paired-prompts", record["previous"]["pin"], record["prompt_receipt"])
        validate_pilot(info, before["report"])
    elif stage == "resume-asr":
        from .resume import check_result

        check_result(info, *resume_binding(record))
    elif stage == "prefix":
        from .prefix import check_prefix

        check_prefix(info, prefix_binding(record))
    elif stage in ("pilot-asr", "complete-asr"):
        from .timing_checks import check_complete, check_pilot

        entry = record["preparation"]
        prepared = guard_receipt("prepare-history", entry["pin"], entry["receipt"])["report"]
        if stage == "pilot-asr":
            check_pilot(info, prepared)
        else:
            check_complete(info, prepared, pilot_binding(record, prepared))
    elif stage == "template":
        require({k: v for k, v in info.items() if k != "pin"} == record["expected"], "template_fixture")
    elif stage == "census":
        require(set(info) == {"pin", "tasks", "estimates"} and info["tasks"] == SOURCE["target_rows"]
                and set(info["estimates"]) == {"index", "text", "audio_upper", "criteria"}, "bad_index")
        for group, cost in info["estimates"].items():
            keys = {"bytes", "max_single_column_raw", "groups", "selected_rows_upper"}
            if group == "audio_upper":
                keys.add("uncompressed_bytes")
            require(set(cost) == keys and all(type(x) is int and x > 0 for x in cost.values()), "bad_estimate")
    elif stage == "presence":
        from .presence import validate

        validate({k: v for k, v in info.items() if k != "pin"})
    elif stage == "riff":
        require(set(info) == {"pin", "tasks", "slots", "counts", "layouts", "differences"}
                and info["tasks"] == SOURCE["target_rows"] and info["slots"] == 936, "bad_slot_count")
        counts = info["counts"]
        require(all(re.fullmatch(r"[a-z_]{1,32}", k) and type(v) is int and v >= 0 for k, v in counts.items())
                and sum(counts.values()) == info["slots"] and counts["null"] == 336, "bad_slot_summary")
        for key, group in info["layouts"].items():
            require(re.fullmatch(r"\d+(_\d+){4}", key) and all(
                re.fullmatch(r"[a-z_]{1,32}", field) and type(value) is int and value >= 0
                for field, value in group.items()), "bad_layout")
        require(sum(x["clips"] for x in info["layouts"].values()) == counts.get("read", 0), "bad_count")
        for field, row in info["differences"].items():
            require(field in ("header_bytes", "physical_minus_data", "physical_minus_riff", "riff_minus_data")
                    and set(row) == {"min", "max", "total", "negative", "equal", "positive", "repeated"}
                    and all(type(value) is int for k, value in row.items() if k != "repeated")
                    and len(row["repeated"]) <= 6
                    and all(re.fullmatch(r"-?\d+", k) and type(v) is int and v > 1
                            for k, v in row["repeated"].items()), "bad_difference")
    elif stage == "headers":
        require(set(info) == {"pin", "tasks", "nulls", "failures", "layouts"}
                and info["tasks"] == SOURCE["target_rows"] and type(info["nulls"]) is int,
                "bad_header_report")
        for item in info["layouts"]:
            require(set(item) == {"format", "channels", "rate", "bits", "stride", "clips", "frames", "duration_ms"}
                    and all(type(x) is int for x in item.values()), "bad_header_summary")
        require(all(re.fullmatch(r"[a-z_]{1,32}", k) and type(v) is int
                    for k, v in info["failures"].items()), "bad_header_failure")
    elif stage in ("prepare-pcm", "prepare-history"):
        expected = record["expected"]
        require(set(info) == {"pin", "stored", "unique", "unique_duration_ms", *expected}
                and all(info[key] == value for key, value in expected.items())
                and type(info["stored"]) is int and 0 < info["stored"] <= record["access"]["wave_storage_mib"] * 1024**2
                and type(info["unique"]) is int and 0 < info["unique"] <= info["turns"]
                and info["stored"] <= 44 * info["turns"] + 2 * info["frames"]
                and type(info["unique_duration_ms"]) is int and 0 < info["unique_duration_ms"] <= info["duration_ms"],
                "bad_preparation")
    else:
        raise ValueError("unsupported_stage")
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STEPS)
    parser.add_argument("--record", required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--prior-receipt")
    args = parser.parse_args()
    record = registered(args.record, args.pin, args.stage, args.prior_receipt)
    limits = window(*record["window"], STEPS[args.stage])
    if args.stage == "paired-decode":
        limits["minimum_gib"]["launch"] = 12
    if args.stage in ("check-resume", "check-dispatch", "check-headroom", "paired-prompts"):
        require(record["limits"]["minimum_gib"] == {"launch": 8, "live": 7}, "stage_memory")
        limits["minimum_gib"]["launch"] = 8
    require(limits["combined_mib"] == record["limits"]["combined_mib"], "memory_limit")
    if args.stage in ("transfer", "prepare-pcm", "prepare-history", "pilot-asr", "complete-asr", "prefix", "resume-asr",
                      "paired-prompts", "paired-decode"):
        limits["disk_gib"] = {"launch": 25, "live": 18} if args.stage == "transfer" else {"launch": 2, "live": 2}
        require(record["limits"]["disk_gib"] == limits["disk_gib"], "disk_limits")
    os.umask(0o077)
    local = {k: os.environ[k] for k in ("LANG", "LC_ALL", "PATH", "TZ", "TMPDIR") if k in os.environ}
    os.environ.clear()
    os.environ.update(local)
    offline()
    sys.path.insert(0, str(ROOT / "scripts"))
    from scripts.reasoning_styletalk_stage import Guard, code

    class SteadyGuard(Guard):
        def check(self, launch=False, child=0):
            super().check(launch, child)
            check_swap(args.stage, initial_swap, self.low, self.log)
            if args.stage in ("check-prefix", "prefix", "check-resume", "resume-asr", *PAIRED):
                self.log["swap_fall_mib"] = initial_swap - self.low
            if launch and time.monotonic() - self.start >= 5 and "controllers" in record:
                independent = record.get("controller_policy") == "per_group_absent_or_exact_sleeping_zero_cpu"
                idle = independent or record.get("controller_policy") == "all_absent_or_exact_sleeping_zero_cpu"
                if args.stage in PAIRED:
                    readings = inspect_bounded(record["controllers"])
                    self.log.update(controller_count=len(readings), controller_rss_kib=readings)
                else:
                    self.log["controller_count"] = inspect_controllers(record["controllers"], idle_or_absent=idle,
                                                                       independent=independent)
                if args.stage in ("complete-asr", "resume-asr", "paired-decode"):
                    bound_worker(self, record["worker_seconds"], time.monotonic())
            if args.stage in PAIRED and not launch:
                readings = self.log["controller_rss_kib"]
                for item in record["controllers"]:
                    key = str(item["pid"])
                    if key not in readings:
                        continue
                    try:
                        current = self.usage(item["pid"]).resident_bytes
                    except ProcessLookupError:
                        continue
                    require(current <= item["max_rss_kib"] * 1024, "controller_rss")
                    readings[key] = max(readings[key], (current + 1023) // 1024)
            if "disk_gib" in limits:
                floor = limits["disk_gib"]["launch" if launch else "live"]
                free = shutil.disk_usage(ROOT).free / 1024**3
                self.log["minimum_disk_gib"] = min(self.log.get("minimum_disk_gib", free), free)
                require(free >= floor, "disk_headroom")

    watch = SteadyGuard({"schema": limits}, args.pin, checkpoint(Path(__file__)))
    initial_swap = watch.low
    folder = WORK / "checks" / args.pin / args.stage
    require(folder.resolve() == folder, "slot_directory")
    folder.mkdir(parents=True)
    output = folder / "run.log"
    watch.log.update(stage=args.stage, limits=limits, previous=args.prior_receipt)
    try:
        supervise(watch, [sys.executable, "-B", "-u", *arguments(record)], output)
        registered(args.record, args.pin, args.stage, args.prior_receipt)
        watch.log["report"] = aggregate(record, output)
        watch.check()
        watch.log["ok"] = True
    except Exception as error:
        watch.log["stop"] = str(error) if isinstance(error, Rejected) else code(error)
        if not args.stage.startswith("check-") and output.is_file() and output.stat().st_size < 128:
            match = re.fullmatch(rb'\{"rejected":"([a-zA-Z_0-9]+)"\}\s*', output.read_bytes())
            if match:
                watch.log["failure"] = match.group(1).decode()
    watch.log["end_utc"] = now()
    if output.is_file():
        watch.log["output_sha256"] = checkpoint(output)
    key = seal(folder / "receipt.json", "guard", watch.log)
    show({"receipt": key, **watch.log})
    return int(not watch.log["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
