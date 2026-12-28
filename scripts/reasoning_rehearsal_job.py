import argparse
import json
import math
import os
import re
import secrets
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from scripts import reasoning_binding_wire as wire
from scripts import reasoning_rehearsal_data as data
from scripts import reasoning_rehearsal_guard as controls
from scripts import reasoning_rehearsal_score as score
from scripts import reasoning_rehearsal_train as train
from scripts import reasoning_verbs_proof as proof
from scripts import reasoning_verbs_review as review
from scripts.reasoning_binding_wire import check
from scripts.reasoning_verbs_review import read_bound, write_new

MIB = 2 ** 20


def home(pin):
    check(re.fullmatch("[a-f0-9]{40}", pin), "pin")
    folder = controls.WORK / pin / "dev"
    check(folder.resolve() == folder, "folder")
    return folder


def bound(path, digest, limit=MIB):
    return wire.parse(read_bound(path, digest, limit))


def write(path, value):
    return write_new(path, wire.raw(value) + b"\n")


def committed(path):
    name = str(path.relative_to(ROOT))
    record = subprocess.run(["git", "show", "HEAD:" + name], cwd=ROOT, stdin=subprocess.DEVNULL,
                            check=True, capture_output=True, timeout=5).stdout
    check(record == controls.read(path), "uncommitted")
    return wire.parse(record)


def verified(pin):
    spec, plan, sources = controls.registered(pin)
    check(spec["study"] == plan["study"] and committed(controls.REGISTRY / "checks.json") == spec, "study")
    first = committed(controls.REGISTRY / "fixture_check.json")
    controls.check_freeze(spec, pin, first["freeze"])
    results = {}
    for stage in controls.STAGES:
        record = committed(controls.REGISTRY / (stage + ".json"))
        check(record["freeze"] == first["freeze"] and record["pin"] == pin, "check_identity")
        check(record["limits"]["window_utc"] == spec["slots"][stage], "check_window")
        results[stage] = controls.guarded(record, stage)
    check(results["fixture_check"]["source_sha256"] == sources, "source_recheck")
    toy = results["toy"]
    check(all(toy[k] is True for k in ("custody", "replay", "deterministic_fit", "local_replay", "callable_reader", "controls")),
          "toy")
    tokenized = results["tokenizer"]
    check(tokenized["public"] == results["fixture_check"]["fixtures"]["public"] and
          all(tokenized["design"][s]["token_bags"] == n * plan["design"]["core_cells"]
              for s, n in plan["splits"].items()), "paired_tokens")
    return plan, sources, results


def entry(expected):
    expected = dict(sorted(expected.items()))
    return f"""import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

root = Path("/content")
out = root / "return.json"
if out.exists():
    raise RuntimeError("occupied")
try:
    for name, sha in {expected!r}.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != sha:
            raise RuntimeError("digest")
    remaining = int(sys.argv[2]) - time.time() - 5
    if not 0 < remaining <= 900:
        raise RuntimeError("window")
    subprocess.run([sys.executable, "-I", "-B", "-u", str(root / "reasoning_rehearsal_train.py"), *sys.argv[1:]],
                   cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   check=True, timeout=remaining)
finally:
    if not out.exists():
        out.write_text(json.dumps(dict(ok=False, packet=sys.argv[1], error="runner_aborted")))
"""


def stage_worker(args):
    check(os.environ.get("RECORDS_PARENT") == str(os.getppid()), "supervisor")
    plan, sources, results = verified(args.pin)
    folder = home(args.pin)
    job = secrets.token_hex(16)
    public, labels = data.bundle(plan)
    recipient = proof.recipient(folder, "dev")
    packet = dict(job=job, lock=args.pin, target="dev", plan=plan, recipients={"dev": recipient},
                  splits=public, supervision=labels, wire={k: results["tokenizer"][k] for k in ("public", "tokens")})
    train.packet_valid(packet)
    check(len(wire.raw(packet)) <= plan["runtime"]["max_packet_mib"] * MIB, "packet_size")
    check({k: wire.pin(v) for k, v in labels.items()} == results["fixture_check"]["fixtures"]["supervision"],
          "supervision")
    uploaded = {"public.json": write_new(folder / "public.json", wire.raw(packet)), "dev.pem": recipient}
    for name in train.SOURCE:
        source = read_bound(ROOT / "scripts" / name, sources["scripts/" + name], MIB)
        uploaded[name] = write_new(folder / name, source)
    bootstrap = write_new(folder / "entry.py", entry(uploaded).encode())
    manifest = dict(job=job, pin=args.pin, source=sources, uploaded=uploaded, entry=bootstrap)
    return dict(bundle=write(folder / "manifest.json", manifest), bytes=sum((folder / k).stat().st_size for k in uploaded))


def stage(args):
    if args.worker:
        try:
            return stage_worker(args)
        except Exception as exc:
            return {"failed": [controls.failure(exc)]}
    start, end = (datetime.fromisoformat(s) for s in (args.start, args.end))
    check(all(t.utcoffset() is not None and not t.utcoffset().total_seconds() for t in (start, end)), "utc")
    check(start.timestamp() <= time.time() < end.timestamp() - 20 and (end - start).total_seconds() <= 180, "window")
    folder = home(args.pin)
    verified(args.pin)
    folder.mkdir(parents=True, mode=0o700, exist_ok=False)
    limits = dict(window_utc=[args.start, args.end], pressure=1, minimum_gib={"launch": 9, "live": 7}, combined_mib=950)
    guard = controls.Guard({"schema": limits}, args.pin, None)
    guard.log.update(stage="stage", limits=limits)
    try:
        controls.supervised(guard, args, script=__file__)
        verified(args.pin)
        guard.check()
        guard.log["ok"] = True
    except Exception as exc:
        guard.log["stop"] = controls.code(exc)
    guard.log["end_utc"] = controls.now()
    return guard.log | {"stage_pin": write(folder / "stage.json", guard.log)}


def staged(pin, stage_pin):
    folder = home(pin)
    plan, sources, results = verified(pin)
    control = bound(folder / "stage.json", stage_pin)
    check(control["pin"] == pin, "stage_identity")
    stage_record = controls.guarded(control, "stage")
    manifest = bound(folder / "manifest.json", stage_record["bundle"])
    check(manifest["source"] == sources and manifest["pin"] == pin, "staged_sources")
    uploaded = manifest["uploaded"]
    check(set(uploaded) == {*train.SOURCE, "public.json", "dev.pem"}, "upload_list")
    for name in train.SOURCE:
        check(uploaded[name] == sources["scripts/" + name], "upload_source")
        read_bound(folder / name, uploaded[name], MIB)
    check(read_bound(folder / "entry.py", manifest["entry"], MIB) == entry(uploaded).encode(), "entry")
    packet = bound(folder / "public.json", uploaded["public.json"], plan["runtime"]["max_packet_mib"] * MIB)
    check(packet["job"] == manifest["job"] and packet["lock"] == pin and packet["plan"] == plan
          and packet["wire"] == {k: results["tokenizer"][k] for k in ("public", "tokens")} and wire.pin(packet) == uploaded["public.json"], "packet_binding")
    train.packet_valid(packet)
    check(uploaded["dev.pem"] == packet["recipients"]["dev"], "recipient_binding")
    read_bound(folder / "dev.pem", uploaded["dev.pem"], 16384)
    check({s: wire.pin(k) for s, k in packet["supervision"].items()} ==
          results["fixture_check"]["fixtures"]["supervision"], "supervision")
    return folder, manifest, packet


def command(folder, manifest, deadline):
    args = ["env", "COLAB_CLI_ASSIGN_RETRIES=0", "COLAB_CLI_REQUEST_TIMEOUT=120",
            "colab-pool", "run", "--account", "auto", "--gpu", "T4", "--session",
            "rehearsal-" + manifest["job"][:10], "--pip", "transformers==5.27.1"]
    for name in sorted(manifest["uploaded"]):
        args.extend(["--upload", f"{folder / name}:/content/{name}"])
    args.extend(["--download", f"/content/return.json:{folder / 'return.json'}",
                 "--download-on-fail", "--timeout", "900", str(folder / "entry.py"),
                 "--", manifest["uploaded"]["public.json"], str(deadline)])
    return args


def issue(args):
    folder, manifest, packet = staged(args.pin, args.stage_pin)
    check(not (folder / "return.json").exists(), "preexisting_result")
    deadline = int(time.time()) + packet["plan"]["runtime"]["max_seconds"]
    argv = command(folder, manifest, deadline)
    receipt = dict(stage_pin=args.stage_pin, deadline=deadline, argv=argv, utc=controls.now())
    return dict(attempt_pin=write(folder / "attempt.json", receipt), command=shlex.join(argv), executed=False,
                deadline=deadline)


def attempt(pin, attempt_pin):
    folder = home(pin)
    custody = bound(folder / "attempt.json", attempt_pin)
    folder, manifest, packet = staged(pin, custody["stage_pin"])
    check(custody["argv"] == command(folder, manifest, custody["deadline"]), "issued_command")
    return folder, manifest, packet, custody


def verify_result(packet, manifest, result, deadline):
    runtime = packet["plan"]["runtime"]
    check(result["ok"] is True and result["stage"] == "sealed" and result["packet"] == wire.pin(packet)
          and all(result[name] == packet[name] for name in ("job", "lock", "target", "recipients")), "return_binding")
    check(result["source_sha256"] == {name: manifest["uploaded"][name] for name in train.SOURCE}, "remote_source")
    check(result["wire_pin"] == wire.pin(packet["wire"]) and result["revision"] == packet["plan"]["revision"]
          and result["transformers"] == packet["plan"]["transformers"], "remote_model")
    check("T4" in result["device"] and result["initial_free"] >= runtime["minimum_free_gib"] * 2 ** 30
          and 0 < result["peak_bytes"] <= runtime["max_reserved_gib"] * 2 ** 30, "device")
    check(deadline - runtime["max_seconds"] <= result["started"] < result["finished"] <= deadline, "deadline")
    check(wire.DIGEST.fullmatch(result["state"]) and result["count"] ==
          len(packet["splits"]["dev"]), "prediction_count")
    steps = {k: v["batches"] for k, v in packet["wire"]["tokens"].items()}
    steps["fit"] = packet["plan"]["training"]["epochs"]
    check(result["steps"] == steps and set(result["sealed"]) == {"dev", "checkpoint"}, "progress")
    for value in result["sealed"].values():
        proof.envelope(value)


def lock(args):
    folder, manifest, packet, custody = attempt(args.pin, args.attempt_pin)
    path = folder / "return.json"
    record = dict(attempt_pin=args.attempt_pin, utc=controls.now(), job=packet["job"], lock=args.pin,
                  complete=False, target="dev")
    if args.missing_return:
        check(not path.exists(), "return_present")
        record.update(receipt=None, stop="missing_return")
    else:
        result = None
        try:
            path = review.regular(path)
            record["return_bytes"] = path.stat().st_size
            check(0 < record["return_bytes"] <= packet["plan"]["runtime"]["max_return_mib"] * MIB, "result_size")
            raw = path.read_bytes()
            check(len(raw) == record["return_bytes"], "unstable_download")
            record["receipt"] = wire.sha(raw)
            result = wire.parse(raw)
            verify_result(packet, manifest, result, custody["deadline"])
            record.update(complete=True, state=result["state"], count=result["count"], peak_bytes=result["peak_bytes"],
                          seconds=result["finished"] - result["started"])
        except Exception as exc:
            record["stop"] = controls.code(exc)
            if isinstance(result, dict):
                record["remote"] = {k: v for k in ("stage", "reason", "error")
                                    if isinstance(v := result.get(k), str) and re.fullmatch("[A-Za-z_]{1,48}", v)}
    record["prediction_pin"] = write(folder / "predictions.json", record)
    controls.save(controls.REGISTRY / "dev_lock.json", record)
    return record


def locked(pin, prediction_pin):
    folder = home(pin)
    verified = committed(controls.REGISTRY / "dev_lock.json")
    record = bound(folder / "predictions.json", prediction_pin)
    check(record["complete"] is True and record["lock"] == pin and record["target"] == "dev"
          and (record | {"prediction_pin": prediction_pin}) == verified, "incomplete_result")
    folder, manifest, packet, custody = attempt(pin, record["attempt_pin"])
    result = bound(folder / "return.json", record["receipt"], packet["plan"]["runtime"]["max_return_mib"] * MIB)
    verify_result(packet, manifest, result, custody["deadline"])
    check(record["job"] == packet["job"] and record["state"] == result["state"], "prediction_binding")
    return folder, manifest, packet, result


def unseal(folder, packet, result, name):
    target = packet["target"]
    container = {"recipients": result["recipients"], "sealed": {target: result["sealed"][name]}}
    payload = proof.decrypt(folder, target, container)
    check(all(payload[k] == packet[k] for k in ("job", "lock", "target")), "sealed_identity")
    if name == "checkpoint":
        check(set(payload) == {"job", "lock", "target", "metrics", "weights"}
              and wire.pin(payload["weights"]) == result["state"], "checkpoint")
    else:
        check(set(payload) == {"job", "lock", "target", "metrics", "rows"}
              and payload["metrics"]["state"] == result["state"], "payload")
        score.predictions(packet["splits"][target], payload["rows"], packet["plan"])
    return payload


def expected_counts(plan):
    width = plan["features"]["width"]
    steps = plan["features"]["max_turns"]
    span = plan["features"]["max_span"]
    c = plan["structure"]
    d, bins = c["hidden"], 2 * c["relative"] + 1
    block = 8 * d * d + 11 * d + bins * c["heads"]
    tower = (2 * width + 1) * d + c["depth"] * block + 2 * d
    writer = tower + (28 + 2 * c["edge_width"]) * (d + 1) + 4 * span + bins
    shared = writer + 5 * (2 * width + 1) + 2 * 16 + 2 * 17
    links = tower + 11 * (d + 1) + 2 * c["edge_width"] * d + bins + 3 * (2 * d + 2)
    pointer = steps * d + (d + 1) * (5 + 6 * d) + 8 * span
    return dict(edits=shared, lexical=shared, links=shared + links, unlinked=shared + links, pointer=shared + pointer)


def timings(values):
    ordered = sorted(values)
    return dict(n=len(values), median_ms=ordered[(len(values) - 1) // 2],
                p95_ms=ordered[math.ceil(.95 * len(values)) - 1], max_ms=ordered[-1])


def verify_timing(timing, plan):
    runtime = plan["runtime"]
    names = set(plan["learners"])
    parity = timing["replay_last_and_current"]
    check(parity["n"] == runtime["prefill_pairs"] and 0 <= parity["state_equal"] <= parity["n"]
          and 0 <= parity["raw_equal"] <= parity["n"] and 0 <= parity["max_score_gap"] <= 1., "cold_replay")
    records = timing["raw_ms"]
    cold = timing["cold_ms"]
    check(timing["parameters"] == expected_counts(plan) and timing["warmups"] == runtime["warmups"]
          and set(timing["arm_state_bytes"]) == names and min(timing["arm_state_bytes"].values()) > 0
          and timing["state_bytes"] == timing["arm_state_bytes"]["edits"], "measurement")
    check(set(records) == {"write", "cached_read", "uncached_read", "output_copy"}, "timing_phases")
    for phase, arms in records.items():
        check(set(arms) == names == set(timing[phase]), "cost_coverage")
        for arm, samples in arms.items():
            check(len(samples) == runtime["timing_pairs"] and all(0 < x < math.inf for x in samples)
                  and timing[phase][arm] == timings(samples), "timings")
    cached = records["cached_read"]
    for arm in names - {"edits"}:
        diff = [x - y for x, y in zip(cached["edits"], cached[arm], strict=True)]
        check(timing["delta_ms"][arm] == timings(diff), "paired_cost")
    check(set(cold) == {"turn_tokens", "turn_prefill", "incremental_write", "current_tokens", "current_prefill",
                        "read_and_copy", "cold_total"}, "cold_names")
    for name, samples in cold.items():
        check(len(samples) == runtime["prefill_pairs"] and all(0 < x < math.inf for x in samples)
              and timings(samples) == timing[name], "cold_samples")
    for i, total in enumerate(cold["cold_total"]):
        check(math.isclose(sum(samples[i] for name, samples in cold.items() if name != "cold_total"), total,
                           rel_tol=1e-8), "cold_total")


def checked_metrics(packet, result, payload, snapshot):
    metrics = payload["metrics"]
    plan, public, labels = packet["plan"], packet["splits"], packet["supervision"]
    check(set(metrics) == {"state", "timing", "calibration", "prefill", "fit", "audit", "prediction_seconds"},
          "metrics")
    check(set(metrics["prefill"]) == set(public), "prefill_count")
    for split, record in metrics["prefill"].items():
        counts = packet["wire"]["tokens"][split]
        check(all(record[k] == counts[k] for k in ("frames", "batches")) and record["seconds"] > 0
              and record["min_cosine"] >= plan["features"]["min_cosine"] and record["independent"] > 0,
              "prefill")
    fit = metrics["fit"]
    config = plan["training"]
    check(fit["parameters"] == expected_counts(plan) and
          fit["steps"] == config["steps"] == config["epochs"] * plan["splits"]["train"] // config["world_batch"]
          and fit["seconds"] > 0 and metrics["prediction_seconds"] > 0, "fit_budget")
    for point in ("first", "last"):
        check(set(fit[point]) == set(plan["learners"]) | {"intent", "cue"}
              and all(math.isfinite(x) for x in fit[point].values()), "fit_loss")
    verify_timing(metrics["timing"], plan)
    expected = {k: metrics[k] for k in ("fit", "timing", "audit", "calibration", "state")}
    expected["prefill"] = {k: v for k, v in metrics["prefill"].items() if k != "dev"}
    recorded = snapshot["metrics"]
    check(set(recorded) == set(expected) | {"replay"} and all(v == recorded[k] for k, v in expected.items()),
          "checkpoint_metrics")
    weights = snapshot["weights"]
    check(weights["plan"] == wire.pin(plan) and weights["calibration"] == metrics["calibration"], "checkpoint_cuts")
    replay = recorded["replay"]
    check(set(replay) == {"calibration", "audit"}, "replay_fields")
    score.predictions(public["audit"], replay["audit"], plan)
    check(score.state_metrics(public["audit"], labels["audit"], replay["audit"], plan) == metrics["audit"],
          "audit_replay")
    check(score.cuts(public["calibration"], labels["calibration"], replay["calibration"], plan) == metrics["calibration"],
          "calibration_replay")
    return metrics | dict(timing={k: v for k, v in metrics["timing"].items() if k not in ("raw_ms", "cold_ms")},
                          peak_bytes=result["peak_bytes"], remote_seconds=result["finished"] - result["started"])


def grade(args):
    folder, _, packet, result = locked(args.pin, args.prediction_pin)
    stamp = dict(pin=args.pin, prediction_pin=args.prediction_pin, utc=controls.now())
    write(folder / "grade_attempt.json", stamp)
    payload = unseal(folder, packet, result, "dev")
    snapshot = unseal(folder, packet, result, "checkpoint")
    metrics = checked_metrics(packet, result, payload, snapshot)
    plan = packet["plan"]
    lock_record = committed(controls.REGISTRY / "dev_lock.json")
    rows, keys, info = data.build("dev", plan, labels=True, locked=lock_record)
    check(rows == packet["splits"]["dev"], "dev_join")
    report = score.evaluate(rows, keys, info, payload["rows"], metrics["calibration"], plan)
    outcome = score.gates(report, metrics["timing"], plan)
    record = dict(stamp, report=report, metrics=metrics, outcome=outcome, passed=outcome["passed"])
    record["grade_pin"] = write(folder / "grade.json", record)
    controls.save(controls.REGISTRY / "dev_grade.json", record)
    return dict(stamp, passed=outcome["passed"], grade_pin=record["grade_pin"], outcome=outcome)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    stages = parser.add_subparsers(dest="stage", required=True)
    for func in (stage, issue, lock, grade):
        sub = stages.add_parser(func.__name__)
        sub.set_defaults(handler=func)
        sub.add_argument("--pin", required=True)
        if func is stage:
            sub.add_argument("--start", required=True)
            sub.add_argument("--end", required=True)
            sub.add_argument("--worker", action="store_true")
        elif func is issue:
            sub.add_argument("--stage-pin", required=True)
        elif func is lock:
            sub.add_argument("--attempt-pin", required=True)
            sub.add_argument("--missing-return", action="store_true")
        else:
            sub.add_argument("--prediction-pin", required=True)
    args = parser.parse_args()
    try:
        output = args.handler(args)
        print(json.dumps(output, sort_keys=True, allow_nan=False))
        return 0 if getattr(args, "worker", False) or output.get("ok", output.get("complete", True)) else 1
    except Exception as exc:
        print(json.dumps({"ok": False, "failed": [controls.failure(exc)]}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
