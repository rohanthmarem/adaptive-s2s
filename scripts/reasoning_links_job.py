import argparse
import json
import math
import os
import re
import secrets
import shlex
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from scripts import reasoning_links_guard as controls
from scripts import reasoning_links_train as train
from scripts import reasoning_links_score as score
from scripts import reasoning_binding_wire as wire
from scripts import reasoning_links_wire as links
from scripts import reasoning_binding_score as prior_score
from scripts import reasoning_verbs_proof as proof
from scripts import reasoning_verbs_review as review
from scripts.reasoning_links_data import fixtures
from scripts.reasoning_binding_wire import check
from scripts.reasoning_verbs_review import read_bound, write_new

MIB = 2 ** 20


def home(pin, target):
    check(re.fullmatch("[a-f0-9]{40}", pin) and target in ("dev", "held"), "pin")
    folder = controls.WORK / pin / target
    check(folder.resolve() == folder, "job_folder")
    return folder


def bound(path, digest, limit=MIB):
    return wire.parse(read_bound(path, digest, limit))


def write(path, data):
    return write_new(path, wire.raw(data) + b"\n")


def verified(pin):
    _, plan, author, sources = controls.registered(pin)
    first = wire.parse(controls.read(controls.REGISTRY / "fixture_check.json"))
    results = {name: controls.receipt(name, pin, first["freeze"]) for name in controls.STAGES}
    check(results["fixture_check"]["source_sha256"] == sources, "source_recheck")
    toy = results["toy"]
    check(toy["custody"] is True and toy["replay"] and toy["deterministic_fit"] and toy["marker_cache"], "toy")
    return plan, author, sources, results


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
    subprocess.run([sys.executable, "-I", "-B", "-u", str(root / "reasoning_links_train.py"), *sys.argv[1:]],
                   cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   check=True, timeout=remaining)
finally:
    if not out.exists():
        out.write_text(json.dumps(dict(ok=False, packet=sys.argv[1], error="runner_aborted")))
"""


def packet_for_dev(pin, plan, author, results, job, recipient):
    data = controls.authorized_splits()
    labels = {s: links.split_key(data[s], fixtures(s)[1], s, plan)[0] for s in ("train", "calibration")}
    for name, rows in labels.items():
        check(wire.pin(rows) == results["fixture_check"]["fixtures"][name]["label_sha256"], "training_labels")
    packet = dict(job=job, lock=pin, target="dev", plan=plan, template=author["prompt"],
                  recipients={"dev": recipient}, splits=data, supervision=labels, wire=results["tokenizer"],
                  weights=None, annotations=fixtures("train", include_key=False)[2])
    train.packet_valid(packet)
    return packet


def stage_worker(args):
    check(os.environ.get("LINKS_PARENT") == str(os.getppid()), "supervisor")
    plan, author, sources, results = verified(args.pin)
    folder = home(args.pin, args.target)
    job = secrets.token_hex(16)
    if args.target == "held":
        weights = passed_development(args.pin, args.dev_grade_pin)
    recipient = proof.recipient(folder, args.target)
    if args.target == "dev":
        packet = packet_for_dev(args.pin, plan, author, results, job, recipient)
        external = None
    else:
        from scripts.reasoning_links_toy import local_tokenizer

        check(args.public.name == "public.jsonl" and wire.DIGEST.fullmatch(args.key_sha256), "public_only")
        public = wire.lines(read_bound(args.public, args.public_sha256, MIB))
        wire.public_audit(controls.authorized_splits() | {"held": public}, plan)
        data = {"held": public}
        report, _, _ = links.encode(local_tokenizer(plan), author["prompt"], data, None, plan)
        check(report["markers"] == results["tokenizer"]["markers"], "marker_release")
        packet = dict(job=job, lock=args.pin, target="held", plan=plan, template=author["prompt"],
                      recipients={"held": recipient}, splits=data, supervision={}, wire=report,
                      weights=weights, annotations=None)
        train.packet_valid(packet)
        external = dict(public=args.public_sha256, key=args.key_sha256, dev_grade=args.dev_grade_pin)
    uploaded = {"public.json": write_new(folder / "public.json", wire.raw(packet)), args.target + ".pem": recipient}
    for name in train.SOURCE:
        content = read_bound(ROOT / "scripts" / name, sources["scripts/" + name], MIB)
        uploaded[name] = write_new(folder / name, content)
    bootstrap = write_new(folder / "entry.py", entry(uploaded).encode())
    manifest = dict(job=job, pin=args.pin, target=args.target, source=sources, uploaded=uploaded, entry=bootstrap,
                    external=external, wire=wire.pin(packet["wire"]))
    return {"bundle": write(folder / "manifest.json", manifest), "tokens": packet["wire"]["tokens"],
            "external": external, "bytes": sum((folder / k).stat().st_size for k in uploaded)}


def stage(args):
    if args.worker:
        try:
            return stage_worker(args)
        except Exception as exc:
            return {"failed": [controls.failure(exc)]}
    external = (args.public, args.public_sha256, args.key_sha256, args.dev_grade_pin)
    check(all(v is None for v in external) if args.target == "dev" else all(external), "stage_scope")
    start, end = (datetime.fromisoformat(s) for s in (args.start, args.end))
    check(all(t.utcoffset() is not None and t.utcoffset().total_seconds() == 0 for t in (start, end)), "utc")
    check(start.timestamp() <= time.time() < end.timestamp() - 20 and (end - start).total_seconds() <= 180, "window")
    folder = home(args.pin, args.target)
    verified(args.pin)
    folder.mkdir(parents=True, mode=0o700, exist_ok=False)
    limits = dict(window_utc=[args.start, args.end], pressure=1, minimum_gib={"launch": 9, "live": 7}, combined_mib=950)
    control = controls.Guard({"schema": limits}, args.pin, None)
    control.log.update(stage="stage", target=args.target, limits=limits)
    try:
        controls.supervised(control, args, script=__file__)
        verified(args.pin)
        control.check()
        control.log["ok"] = True
    except Exception as exc:
        control.log["stop"] = controls.code(exc)
    control.log["end_utc"] = controls.now()
    return control.log | {"stage_pin": write(folder / "stage.json", control.log)}


def staged(pin, target, stage_pin):
    folder = home(pin, target)
    plan, author, sources, results = verified(pin)
    control = bound(folder / "stage.json", stage_pin)
    check(control["pin"] == pin and control["stage"] == "stage" and control["target"] == target
          and control["ok"] is True and control["max_pressure"] == 1 and control["peak_mib"] <= 950
          and control["min_gib"] >= 7 and control["growth_mib"] == control["new_swapouts"] == 0
          and control["samples"] >= 5 and control["stable_seconds"] >= 5
          and "pool_checked_utc" in control, "staging")
    manifest = bound(folder / "manifest.json", control["result"]["bundle"])
    check(manifest["source"] == sources and manifest["pin"] == pin and manifest["target"] == target
          and manifest["external"] == control["result"]["external"], "staged_sources")
    uploaded = manifest["uploaded"]
    check(set(uploaded) == {*train.SOURCE, "public.json", target + ".pem"}, "upload_list")
    for name in train.SOURCE:
        check(uploaded[name] == sources["scripts/" + name], "upload_source")
        read_bound(folder / name, uploaded[name], MIB)
    check(read_bound(folder / "entry.py", manifest["entry"], MIB) == entry(uploaded).encode(), "entry")
    packet = bound(folder / "public.json", uploaded["public.json"], 12 * MIB)
    check(packet["job"] == manifest["job"] and packet["lock"] == pin and packet["target"] == target
          and packet["plan"] == plan and packet["template"] == author["prompt"]
          and wire.pin(packet["wire"]) == manifest["wire"] and wire.pin(packet) == uploaded["public.json"],
          "packet_binding")
    train.packet_valid(packet)
    check(uploaded[target + ".pem"] == packet["recipients"][target], "recipient_binding")
    read_bound(folder / (target + ".pem"), uploaded[target + ".pem"], 16384)
    if target == "dev":
        check(manifest["external"] is None and packet["wire"] == results["tokenizer"], "development_inputs")
        for name, labels in packet["supervision"].items():
            check(wire.pin(labels) == results["fixture_check"]["fixtures"][name]["label_sha256"], "supervision")
    else:
        weights = passed_development(pin, manifest["external"]["dev_grade"])
        check(wire.pin(packet["weights"]) == wire.pin(weights), "frozen_state")
    return folder, manifest, packet


def command(folder, manifest, deadline):
    args = ["env", "COLAB_CLI_ASSIGN_RETRIES=0", "COLAB_CLI_REQUEST_TIMEOUT=120",
            "colab-pool", "run", "--account", "auto", "--gpu", "T4", "--session",
            "links-" + manifest["job"][:10], "--pip", "transformers==5.27.1"]
    for name in sorted(manifest["uploaded"]):
        args.extend(["--upload", f"{folder / name}:/content/{name}"])
    args.extend(["--download", f"/content/return.json:{folder / 'return.json'}",
                 "--download-on-fail", "--timeout", "900", str(folder / "entry.py"),
                 "--", manifest["uploaded"]["public.json"], str(deadline)])
    return args


def issue(args):
    folder, manifest, packet = staged(args.pin, args.target, args.stage_pin)
    check(not (folder / "return.json").exists(), "preexisting_result")
    deadline = int(time.time()) + packet["plan"]["runtime"]["max_seconds"]
    argv = command(folder, manifest, deadline)
    receipt = {"stage_pin": args.stage_pin, "deadline": deadline, "argv": argv, "utc": controls.now()}
    return {"attempt_pin": write(folder / "attempt.json", receipt), "deadline": deadline,
            "command": shlex.join(argv), "executed": False}


def attempt(pin, target, attempt_pin):
    folder = home(pin, target)
    custody = bound(folder / "attempt.json", attempt_pin)
    folder, manifest, packet = staged(pin, target, custody["stage_pin"])
    check(custody["argv"] == command(folder, manifest, custody["deadline"]), "issued_command")
    return folder, manifest, packet, custody


def verify_result(packet, manifest, result, deadline):
    plan, target = packet["plan"], packet["target"]
    runtime = plan["runtime"]
    check(result["ok"] is True and result["stage"] == "sealed" and result["packet"] == wire.pin(packet)
          and all(result[name] == packet[name] for name in ("job", "lock", "target", "recipients")), "return_binding")
    check(result["source_sha256"] == {name: manifest["uploaded"][name] for name in train.SOURCE}, "remote_source")
    check(result["wire_pin"] == wire.pin(packet["wire"]) and result["revision"] == plan["revision"]
          and result["transformers"] == plan["transformers"], "remote_model")
    check("T4" in result["device"] and result["initial_free"] >= runtime["minimum_free_gib"] * 2 ** 30
          and 0 < result["peak_bytes"] <= runtime["max_reserved_gib"] * 2 ** 30, "device")
    check(deadline - runtime["max_seconds"] <= result["started"] < result["finished"] <= deadline, "deadline")
    check(wire.DIGEST.fullmatch(result["state"]) and
          result["count"] == len(packet["splits"][target]) * len(plan["arms"]), "prediction_count")
    expected_steps = {k: v["batches"] for k, v in packet["wire"]["tokens"].items()}
    sealed = {target}
    if target == "dev":
        expected_steps["fit"] = plan["training"]["epochs"]
        sealed.add("checkpoint")
    else:
        check(result["state"] == wire.pin(packet["weights"]), "changed_weights")
    check(result["steps"] == expected_steps and set(result["sealed"]) == sealed, "progress")
    for value in result["sealed"].values():
        proof.envelope(value)


def lock(args):
    folder, manifest, packet, custody = attempt(args.pin, args.target, args.attempt_pin)
    path = folder / "return.json"
    record = dict(attempt_pin=args.attempt_pin, utc=controls.now(), job=packet["job"], lock=args.pin,
                  complete=False, target=args.target)
    if args.missing_return:
        check(not path.exists(), "return_present")
        record.update(receipt=None, stop="missing_return")
    else:
        path = review.regular(path)
        check(path.stat().st_size <= 16 * MIB, "result_size")
        raw = path.read_bytes()
        record["receipt"] = wire.sha(raw)
        result = None
        try:
            result = wire.parse(raw)
            verify_result(packet, manifest, result, custody["deadline"])
            record.update(complete=True, state=result["state"], count=result["count"], peak_bytes=result["peak_bytes"],
                          seconds=result["finished"] - result["started"])
        except Exception as exc:
            record["stop"] = controls.code(exc)
            if isinstance(result, dict):
                record["remote"] = {k: v for k in ("stage", "reason", "error")
                                    if isinstance(v := result.get(k), str) and re.fullmatch("[A-Za-z_]{1,48}", v)}
    return record | {"prediction_pin": write(folder / "predictions.json", record)}


def locked(pin, target, prediction_pin):
    folder = home(pin, target)
    record = bound(folder / "predictions.json", prediction_pin)
    check(record["complete"] is True and record["lock"] == pin and record["target"] == target, "incomplete_result")
    folder, manifest, packet, custody = attempt(pin, target, record["attempt_pin"])
    result = bound(folder / "return.json", record["receipt"], 16 * MIB)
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
        wire.prediction_index(packet["splits"][target], payload["rows"], packet["plan"]["arms"])
    return payload


def checked_metrics(packet, result, payload):
    metrics = payload["metrics"]
    plan, target = packet["plan"], packet["target"]
    check(set(metrics["prefill"]) == set(packet["splits"]), "prefill_count")
    for split, record in metrics["prefill"].items():
        wire_counts = packet["wire"]["tokens"][split]
        check(record["texts"] == wire_counts["prefixes"] and record["batches"] == wire_counts["batches"]
              and record["foreground_checks"] == record["texts"] - wire_counts["foregrounds"]
              and record["min_cosine"] >= .98 and record["independent"] > 0 and record["seconds"] > 0, "prefill")
    check(metrics["probe_raw"]["history_tokens"] == 48 and metrics["probe_raw"]["warmups_each"] == 8
          and metrics["prediction_seconds"] > 0, "timing_setup")
    raw = metrics["probe_raw"]["milliseconds"]
    check(set(raw) == {"links", "binding", "unlinked"}, "timing_arms")
    for arm in ("binding", "unlinked"):
        deltas = [x - y for x, y in zip(raw["links"], raw[arm], strict=True)]
        check(train.timings(deltas) == metrics["delta_ms"][arm], "paired_cost")
    for arm, samples in raw.items():
        check(len(samples) == plan["runtime"]["timing_pairs"] and all(0 < x < math.inf for x in samples)
              and train.timings(samples) == metrics["probe"][arm], "timings")
    if target == "dev":
        fit = metrics["fit"]
        count = plan["splits"]["train"]["worlds"]
        cfg = plan["training"]
        check(fit["steps"] == count // cfg["world_batch"] * cfg["epochs"] == cfg["step_count"]
              and fit["worlds"] == count and fit["seconds"] > 0, "fit")
        width = plan["features"]["width"]
        c = plan["structure"]
        d, bins = c["hidden"], 2 * c["relative"] + 1
        block = 8 * d * d + 11 * d + bins * c["heads"]
        relational = (2 * width + 1) * d + c["depth"] * block + 2 * d + 11 * (d + 1)
        relational += 2 * c["edge_width"] * d + bins + 3 * (2 * d + 2)
        heads = {"gate": 5 * (width + 1), "binding": 5 * width + 3, "links": relational,
                 "unlinked": relational} | dict.fromkeys(("end", "lexical", "latest"), 6 * (width + 1))
        check(fit["parameters"] == heads and set(metrics["calibration"]) == set(heads), "head_count")
        for point in ("first", "last"):
            check(set(fit[point]) == set(heads) and all(math.isfinite(x) for x in fit[point].values()), "fit_loss")
        check(all(m["value"] in plan["calibration"]["temperatures"] and math.isfinite(m["nll"]) and m["n"] > 0
                  for m in metrics["calibration"].values()), "calibration")
    else:
        check("fit" not in metrics and "calibration" not in metrics, "held_refit")
    return {k: v for k, v in metrics.items() if k != "probe_raw"} | {
        "peak_bytes": result["peak_bytes"], "remote_seconds": result["finished"] - result["started"]
    }


def development(pin, prediction_pin):
    folder, manifest, packet, result = locked(pin, "dev", prediction_pin)
    payload = unseal(folder, packet, result, "dev")
    snapshot = unseal(folder, packet, result, "checkpoint")
    metrics = checked_metrics(packet, result, payload)
    check(snapshot["metrics"]["fit"] == metrics["fit"] and
          snapshot["metrics"]["calibration"] == metrics["calibration"] and
          snapshot["weights"]["temperatures"] == {k: r["value"] for k, r in metrics["calibration"].items()},
          "checkpoint_metrics")
    rows, keys, _ = fixtures("dev")
    registered = controls.receipt("fixture_check", pin)["fixtures"]["dev"]
    check(rows == packet["splits"]["dev"] and wire.pin(keys) == registered["key_sha256"], "dev_join")
    report = score.grade(packet["plan"], "dev", rows, keys, payload["rows"])
    return folder, dict(report=report, metrics=metrics, prediction_pin=prediction_pin, pin=pin), snapshot["weights"]


def grade(args):
    folder, record, _ = development(args.pin, args.prediction_pin)
    return record | {"grade_pin": write(folder / "grade.json", record)}


def passed_development(pin, grade_pin):
    dev = home(pin, "dev")
    record = bound(dev / "grade.json", grade_pin)
    check(record["report"]["passed"] is True, "development_failed")
    _, revised, weights = development(pin, record["prediction_pin"])
    check(wire.pin(record) == wire.pin(revised) and revised["report"]["passed"] is True, "recomputed_grade")
    return weights


def export(args):
    folder, manifest, packet, result = locked(args.pin, "held", args.prediction_pin)
    payload = unseal(folder, packet, result, "held")
    metrics = checked_metrics(packet, result, payload)
    external = manifest["external"]
    record = dict(split="held", complete=True, pin=args.pin, prediction_pin=args.prediction_pin, state=result["state"],
                  public=external["public"], key=external["key"], dev_grade=external["dev_grade"])
    development_record = bound(home(args.pin, "dev") / "grade.json", external["dev_grade"])
    record["dev_won_control"] = development_record["report"]["beats_unlinked"]
    release = folder / "evaluator"
    release.mkdir(mode=0o700, exist_ok=False)
    record["predictions"] = write_new(release / "predictions.jsonl", wire.jsonl(payload["rows"]))
    for k, source in (("wire", wire.__file__), ("score", score.__file__),
                      ("base_score", prior_score.__file__), ("link_wire", links.__file__),
                      ("protocol", controls.REGISTRY / "protocol.json")):
        path = Path(source)
        digest = manifest["source"][str(path.relative_to(ROOT))]
        record[k] = write_new(release / path.name, read_bound(path, digest, MIB))
    return dict(directory=str(release), lock_sha256=write(release / "lock.json", record), metrics=metrics)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    stages = parser.add_subparsers(dest="stage", required=True)
    for func in (stage, issue, lock, grade, export):
        sub = stages.add_parser(func.__name__)
        sub.set_defaults(handler=func)
        sub.add_argument("--pin", required=True)
        if func in (stage, issue, lock):
            sub.add_argument("--target", required=True, choices=("dev", "held"))
        if func is stage:
            sub.add_argument("--start", required=True)
            sub.add_argument("--end", required=True)
            sub.add_argument("--worker", action="store_true")
            sub.add_argument("--public", type=Path)
            sub.add_argument("--public-sha256")
            sub.add_argument("--key-sha256")
            sub.add_argument("--dev-grade-pin")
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
