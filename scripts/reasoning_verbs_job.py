import argparse
import json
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

from scripts import reasoning_verbs_guard as controls
from scripts import reasoning_verbs_proof as proof
from scripts import reasoning_verbs_review as review
from scripts import reasoning_verbs_wire as wire
from scripts.reasoning_verbs_wire import check
from scripts.reasoning_verbs_review import read_bound, write_new

SOURCE = tuple("reasoning_verbs_" + name + ".py" for name in ("train", "model", "wire"))
REVIEW = ROOT / "out/verbs_masked"
MIB = 2**20


def home(pin):
    check(re.fullmatch("[a-f0-9]{40}", pin), "pin")
    folder = controls.WORK / pin / "parent"
    check(folder.resolve() == folder, "job_folder")
    return folder


def bound(path, digest, limit=MIB):
    return wire.parse(read_bound(path, digest, limit))


def write(path, data):
    return write_new(path, wire.raw(data) + b"\n")


def verified(pin):
    _, plan, fixture, sources = controls.registered(pin)
    first = wire.parse(controls.read(controls.REGISTRY / "fixture_check.json"))
    results = {name: controls.receipt(name, pin, first["freeze"]) for name in controls.STAGES}
    check(results["fixture_check"]["source_sha256"] == sources, "source_recheck")
    check(results["toy"]["gated_reversal"] is True and results["toy"]["custody"] is True, "toy")
    return plan, fixture, sources, results["tokenizer"]


def public_splits(path, digest, plan):
    check(path.name == "public.jsonl", "public_only")
    public = review.lines(read_bound(path, digest, MIB), MIB)
    splits = controls.authorized_splits() | {"held": public}
    wire.audit(splits, plan)
    return splits


def match_wires(prior, combined):
    check(prior["ids"] == combined["ids"], "verb_drift")
    for block in ("data", "wire"):
        for key, value in prior[block].items():
            check(combined[block][key] == value, "trainer_drift")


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
    if not 0 < remaining <= 2400:
        raise RuntimeError("window")
    subprocess.run([sys.executable, "-I", "-B", "-u", str(root / "reasoning_verbs_train.py"), *sys.argv[1:]],
                   cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   check=True, timeout=remaining)
finally:
    if not out.exists():
        out.write_text(json.dumps(dict(ok=False, packet=sys.argv[1], error="runner_aborted")))
"""


def stage_worker(args):
    from scripts.reasoning_verbs_mock import local_tokenizer

    check(os.environ.get("VERBS_PARENT") == str(os.getppid()), "supervisor")
    plan, fixture, sources, prior = verified(args.pin)
    splits = public_splits(args.public, args.public_sha256, plan)
    report, _ = wire.encode(local_tokenizer(plan), fixture["prompt"], splits, plan)
    match_wires(prior, report)
    folder = home(args.pin)
    recipients = {stage: proof.recipient(folder, stage) for stage in ("dev", "held")}
    check(recipients["dev"] != recipients["held"], "certificates")
    job = secrets.token_hex(16)
    packet = {"job": job, "lock": args.pin, "plan": plan, "fixture": fixture,
              "splits": splits, "recipients": recipients, "wire": report}
    packet_sha = write_new(folder / "public.json", wire.raw(packet))
    uploaded = {"public.json": packet_sha} | {s + ".pem": d for s, d in recipients.items()}
    for name in SOURCE:
        path = ROOT / "scripts" / name
        uploaded[name] = write_new(folder / name, read_bound(path, sources["scripts/" + name], MIB))
    bootstrap = write_new(folder / "entry.py", entry(uploaded).encode())
    manifest = {"job": job, "pin": args.pin, "source": sources, "uploaded": uploaded, "entry": bootstrap,
                "public": args.public_sha256, "held_input_pin": wire.pin(splits["held"]), "wire": wire.pin(report)}
    return {"bundle": write(folder / "manifest.json", manifest), "held_rows": len(splits["held"]),
            "public_sha256": args.public_sha256, "wire": report["wire"], "overlap": report["data"]}


def stage(args):
    if args.worker:
        try:
            return stage_worker(args)
        except Exception as exc:
            return {"failed": [controls.failure(exc)]}
    start, end = (datetime.fromisoformat(s) for s in (args.start, args.end))
    check(all(t.utcoffset() is not None and t.utcoffset().total_seconds() == 0 for t in (start, end)), "utc")
    check(start.timestamp() <= time.time() < end.timestamp() - 20 and
          (end - start).total_seconds() <= 180, "window")
    folder = home(args.pin)
    verified(args.pin)
    folder.mkdir(mode=0o700, exist_ok=False)
    limits = dict(window_utc=[args.start, args.end], pressure=1, minimum_gib={"launch": 9, "live": 7},
                  combined_mib=950)
    control = controls.Guard({"schema": limits}, args.pin, None)
    control.log.update(stage="stage", limits=limits)
    try:
        controls.supervised(control, args, script=__file__)
        verified(args.pin)
        control.check()
        control.log["ok"] = True
    except Exception as exc:
        control.log["stop"] = controls.code(exc)
    control.log["end_utc"] = controls.now()
    digest = write(folder / "stage.json", control.log)
    return control.log | {"stage_pin": digest}


def staged(pin, stage_pin):
    folder = home(pin)
    plan, fixture, sources, prior = verified(pin)
    control = bound(folder / "stage.json", stage_pin)
    check(control["pin"] == pin and control["stage"] == "stage" and control["ok"] is True
          and control["max_pressure"] == 1 and control["peak_mib"] <= 950 and control["min_gib"] >= 7
          and control["growth_mib"] == control["new_swapouts"] == 0 and control["samples"] >= 5, "staging")
    manifest = bound(folder / "manifest.json", control["result"]["bundle"])
    check(manifest["source"] == sources and manifest["pin"] == pin
          and manifest["public"] == control["result"]["public_sha256"], "staged_sources")
    uploaded = manifest["uploaded"]
    check(set(uploaded) == {*SOURCE, "public.json", "dev.pem", "held.pem"}, "upload_list")
    for name in SOURCE:
        check(uploaded[name] == sources["scripts/" + name], "upload_source")
        read_bound(folder / name, uploaded[name], MIB)
    check(read_bound(folder / "entry.py", manifest["entry"], MIB) == entry(uploaded).encode(), "entry")
    packet = bound(folder / "public.json", uploaded["public.json"], 4 * MIB)
    check(packet["job"] == manifest["job"] and packet["lock"] == pin and packet["plan"] == plan
          and packet["fixture"] == fixture and wire.pin(packet["wire"]) == manifest["wire"]
          and wire.pin(packet) == uploaded["public.json"], "packet_binding")
    for kind in ("dev", "held"):
        check(uploaded[kind + ".pem"] == packet["recipients"][kind], "recipient_binding")
        read_bound(folder / (kind + ".pem"), uploaded[kind + ".pem"], 16384)
    check(wire.pin(packet["splits"]["held"]) == manifest["held_input_pin"], "public_binding")
    check(wire.audit(packet["splits"], plan) == packet["wire"]["data"], "identity")
    match_wires(prior, packet["wire"])
    return folder, manifest, packet


def command(folder, manifest, deadline):
    args = ["env", "COLAB_CLI_ASSIGN_RETRIES=0", "COLAB_CLI_REQUEST_TIMEOUT=120",
            "colab-pool", "run", "--account", "auto", "--gpu", "T4", "--session",
            "verbs-" + manifest["job"][:10], "--pip", "transformers==5.27.1"]
    for name in ("public.json", "dev.pem", "held.pem", *SOURCE):
        args.extend(["--upload", f"{folder / name}:/content/{name}"])
    args.extend(["--download", f"/content/return.json:{folder / 'return.json'}",
                 "--download-on-fail", "--timeout", "2400", str(folder / "entry.py"),
                 "--", manifest["uploaded"]["public.json"], str(deadline)])
    return args


def issue(args):
    folder, manifest, packet = staged(args.pin, args.stage_pin)
    check(not (folder / "return.json").exists(), "preexisting_result")
    deadline = int(time.time()) + packet["plan"]["resources"]["seconds_max"]
    argv = command(folder, manifest, deadline)
    receipt = {"stage_pin": args.stage_pin, "deadline": deadline, "argv": argv, "utc": controls.now()}
    return {"attempt_pin": write(folder / "attempt.json", receipt), "deadline": deadline,
            "command": shlex.join(argv), "executed": False}


def attempt(pin, attempt_pin):
    folder = home(pin)
    custody = bound(folder / "attempt.json", attempt_pin)
    folder, manifest, packet = staged(pin, custody["stage_pin"])
    check(custody["argv"] == command(folder, manifest, custody["deadline"]), "issued_command")
    return folder, manifest, packet, custody


def lock(args):
    folder, manifest, packet, custody = attempt(args.pin, args.attempt_pin)
    path = folder / "return.json"
    record = dict(attempt_pin=args.attempt_pin, utc=controls.now(), job=packet["job"], lock=args.pin,
                  complete=False)
    if args.missing_return:
        check(not path.exists(), "return_present")
        record.update(receipt=None, stop="missing_return")
        return record | {"prediction_pin": write(folder / "predictions.json", record)}
    path = review.regular(path)
    check(path.stat().st_size <= 16 * MIB, "result_size")
    raw = path.read_bytes()
    record["receipt"] = wire.sha(raw)
    result = None
    try:
        result = wire.parse(raw)
        passed = proof.verify_progress(packet, result, custody["deadline"], {k: manifest["uploaded"][k] for k in SOURCE})
        record.update(complete=True, mechanical=passed, counts=result["counts"], development=result["development"])
    except Exception as exc:
        record["stop"] = controls.code(exc)
        if isinstance(result, dict):
            record["remote_error"] = safe_failure(result)
    digest = write(folder / "predictions.json", record)
    return record | {"prediction_pin": digest}


def safe_failure(result):
    names = ("stage", "reason", "error")
    allowed = {k: v for k in names if isinstance(v := result.get(k), str)
               and re.fullmatch("[A-Za-z_]{1,48}", v)}
    if type(result.get("peak_bytes")) is int:
        allowed["peak_bytes"] = result["peak_bytes"]
    return allowed


def locked(pin, prediction_pin):
    folder = home(pin)
    record = bound(folder / "predictions.json", prediction_pin)
    check(record["complete"] is True and record["lock"] == pin, "incomplete_result")
    folder, manifest, packet, custody = attempt(pin, record["attempt_pin"])
    result = bound(folder / "return.json", record["receipt"], 16 * MIB)
    passed = proof.verify_progress(packet, result, custody["deadline"], {k: manifest["uploaded"][k] for k in SOURCE})
    check(record["job"] == packet["job"] and record["mechanical"] == passed, "prediction_binding")
    return folder, packet, result, passed


def unpack(folder, packet, result, stage):
    payload = proof.decrypt(folder, stage, result)
    rows = proof.validate_payload(payload, result, packet, stage)
    return payload, rows


def open_dev(args):
    folder, packet, result, _ = locked(args.pin, args.prediction_pin)
    check(not (folder / "review.json").exists(), "existing_review")
    inputs = packet["splits"]["dev"]
    _, rows = unpack(folder, packet, result, "dev")
    identifier = secrets.token_hex(16)
    path = REVIEW / identifier
    assignment = review.publish(path, inputs, rows)
    link = {"prediction_pin": args.prediction_pin, "identifier": identifier, "assignment": assignment}
    review_pin = write(folder / "review.json", link)
    return {"review_pin": review_pin, "manifest": str(path / "manifest.json"),
            "manifest_sha256": assignment["manifest"], "review_rows": wire.parse(
                (path / "manifest.json").read_bytes())["rows"]}


def graded(pin, review_pin, grade_path, grade_sha):
    folder = home(pin)
    link = bound(folder / "review.json", review_pin)
    check(wire.TOKEN.fullmatch(link["identifier"]), "review_id")
    folder, packet, result, passed = locked(pin, link["prediction_pin"])
    _, rows = unpack(folder, packet, result, "dev")
    assignment = link["assignment"]
    metrics = review.join(REVIEW / link["identifier"], packet["splits"]["dev"], rows, packet["plan"],
                          assignment, assignment["manifest"], grade_path, grade_sha)
    return {"prediction_pin": link["prediction_pin"], "review_pin": review_pin, "grades_sha256": grade_sha,
            "manifest_sha256": assignment["manifest"], "metrics": metrics, "mechanical": passed,
            "eligible": passed and metrics["pass"]}, folder, packet, result


def grade(args):
    folder = home(args.pin)
    path = folder / "grade_record.json"
    check(not path.exists(), "grades_already_joined")
    decision, _, _, _ = graded(args.pin, args.review_pin, args.grades, args.grades_sha256)
    write_new(folder / "grades.jsonl", read_bound(args.grades, args.grades_sha256, MIB))
    return decision | {"decision_pin": write(path, decision)}


def open_held(args):
    folder = home(args.pin)
    decision = bound(folder / "grade_record.json", args.decision_pin)
    check(decision.get("eligible") is True, "sealed")
    expected, folder, packet, result = graded(args.pin, decision["review_pin"], folder / "grades.jsonl",
                                               decision["grades_sha256"])
    check(expected["eligible"] is True and wire.raw(decision) == wire.raw(expected), "grade_binding")
    target = folder / "released"
    check(not target.exists() and target.resolve() == target, "already_open")
    payload, rows = unpack(folder, packet, result, "held")
    target.mkdir(mode=0o700)
    data = write_new(target / "outputs.jsonl", review.jsonlines(rows))
    proof_pin = write(target / "evidence.json", payload)
    report = {"decision_pin": args.decision_pin, "rows": len(rows), "outputs_sha256": data,
              "evidence_sha256": proof_pin, "prediction_pin": decision["prediction_pin"]}
    return report | {"release_pin": write(target / "receipt.json", report)}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(required=True, dest="stage")
    actions = {"stage": (stage, ("start", "end", "public-sha256")), "issue": (issue, ("stage-pin",)),
               "lock": (lock, ("attempt-pin",)), "open-dev": (open_dev, ("prediction-pin",)),
               "grade": (grade, ("review-pin", "grades-sha256")), "open-held": (open_held, ("decision-pin",))}
    for name, (method, options) in actions.items():
        sub = subs.add_parser(name)
        sub.set_defaults(method=method)
        sub.add_argument("--pin", required=True)
        for option in options:
            sub.add_argument("--" + option, required=True)
        if name == "stage":
            sub.add_argument("--public", required=True, type=Path)
            sub.add_argument("--worker", action="store_true")
        if name == "lock":
            sub.add_argument("--missing-return", action="store_true")
        if name == "grade":
            sub.add_argument("--grades", required=True, type=Path)
    args = parser.parse_args()
    try:
        outcome = args.method(args)
    except Exception as exc:
        print(json.dumps({"ok": False, "stop": controls.code(exc)}))
        return 1
    print(json.dumps(outcome, sort_keys=True, allow_nan=False))
    return int(outcome.get("ok") is False or outcome.get("complete") is False)


if __name__ == "__main__":
    raise SystemExit(main())
