import argparse
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from scripts import reasoning_binding_wire as wire
from scripts.reasoning_requests_guard import Guard, THREAD_LIMITS, supervise
from scripts.reasoning_styletalk_stage import code as guard_code, window

REGISTRY = ROOT / "experiments/reasoning/records"
WORK = ROOT / "out/reasoning/records"
STAGES = ("fixture_check", "toy", "tokenizer")
CAPS = dict(red=155, fixture_check=155, toy=600, tokenizer=950, stage=950)
RED = "test_reasoning_records_study.Counterfactual.test_reject_extra_word_in_same_word_reversal"
check = wire.check


def now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def read(path):
    check(path.resolve() == path and path.is_file(), "path")
    return path.read_bytes()


def save(path, value):
    with path.open("xb") as stream:
        stream.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n")


def code(exc):
    return str(exc) if isinstance(exc, wire.Rejected) else guard_code(exc)


def failure(exc):
    locations = []
    frame = exc.__traceback__
    while frame is not None:
        name = Path(frame.tb_frame.f_code.co_filename).name
        if name.startswith(("reasoning_records_", "reasoning_links_", "reasoning_binding_")):
            locations.append([name, frame.tb_lineno])
        frame = frame.tb_next
    return {"type": code(exc), "locations": locations}


def blob(data):
    return wire.hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def registered(pin, *, red=False):
    content = read(REGISTRY / ("red_continuation_checks.json" if red else "checks.json"))
    check(blob(content) == pin, "registration")
    spec = wire.parse(content)
    hashes = {}
    for filename, expected in spec["source_git_blobs"].items():
        path = ROOT / filename
        check(path.is_relative_to(ROOT), "source_path")
        data = read(path)
        check(blob(data) == expected, "changed_source")
        hashes[filename] = wire.sha(data)
    plan = None if red else wire.parse(read(REGISTRY / "protocol.json"))
    return spec, plan, hashes


def check_freeze(spec, pin, freeze):
    check(re.fullmatch("[a-f0-9]{40}", freeze), "freeze")
    expected = spec["source_git_blobs"] | {str((REGISTRY / "checks.json").relative_to(ROOT)): pin}
    command = ["git", "ls-tree", freeze, "--", *expected]
    tree = subprocess.run(command, cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True,
                          check=True, timeout=5, text=True).stdout
    files = {}
    for line in tree.splitlines():
        header, name = line.split("\t")
        mode, kind, digest = header.split()
        check(mode in ("100644", "100755") and kind == "blob", "committed_file")
        files[name] = digest
    check(files == expected, "freeze_files")


def guarded(log, stage):
    check(log["ok"] is True and log["stage"] == stage and log["max_pressure"] == 1
          and log["growth_mib"] == log["new_swapouts"] == 0 and log["peak_mib"] <= CAPS[stage]
          and log["samples"] >= 5 and log["min_gib"] >= 7 and log["stable_seconds"] >= 5
          and "pool_checked_utc" in log, "guard_receipt")
    return log["result"]


def receipt(stage, pin, freeze=None):
    check(stage in STAGES, "stage")
    obj = wire.parse(read(REGISTRY / (stage + ".json")))
    check(obj["pin"] == pin and (freeze is None or obj["freeze"] == freeze), "wrong_freeze")
    return guarded(obj, stage)


def suite(red, count):
    sys.path.insert(0, str(ROOT / "tests"))
    name = RED if red else "test_reasoning_records_study"
    tests = unittest.defaultTestLoader.loadTestsFromName(name)
    result = unittest.TextTestRunner(stream=io.StringIO()).run(tests)
    check(not {"numpy", "torch", "transformers", "mlx"}.intersection(sys.modules), "unexpected_import")
    if red or result.wasSuccessful():
        check(result.testsRun == count and not result.skipped and not result.expectedFailures
              and not result.unexpectedSuccesses, "test_count")
    if red:
        check(not result.errors and len(result.failures) == 1 and result.failures[0][0].id() == RED, "red_result")
        last = result.failures[0][1].strip().splitlines()[-1]
        check(last == "AssertionError: Rejected not raised", "wrong_failure")
        return dict(case=RED, expected_failure=last, tests=result.testsRun)
    if result.wasSuccessful():
        return {"passed": result.testsRun}
    failures = []
    for case, detail in result.errors + result.failures:
        kind, _, reason = detail.splitlines()[-1].partition(": ")
        record = dict(case=case.id(), type=kind if re.fullmatch(r"[\w.]+", kind) else "unknown")
        if kind.endswith("Rejected") and re.fullmatch("[a-z_]{1,48}", reason):
            record["reason"] = reason
        record["locations"] = re.findall(r'/(test_reasoning_records_study|reasoning_records_\w+)\.py", line (\d+)', detail)
        failures.append(record)
    return {"failed": failures, "ran": result.testsRun, "registered": count}


def worker(args):
    check(os.environ.get("RECORDS_PARENT") == str(os.getppid()), "supervisor")
    red = args.stage == "red"
    spec, plan, hashes = registered(args.pin, red=red)
    if red:
        return suite(True, 1) | {"source_sha256": hashes}
    for previous in STAGES[:STAGES.index(args.stage)]:
        receipt(previous, args.pin, args.freeze)
    if args.stage == "fixture_check":
        tests = suite(False, spec["tests"])
        if "failed" in tests:
            return tests
        from scripts import reasoning_records_data as data

        return tests | {"source_sha256": hashes, "fixtures": data.audit(plan)}
    first = receipt("fixture_check", args.pin)
    check(first["source_sha256"] == hashes, "source_sha256")
    if args.stage == "toy":
        from scripts.reasoning_records_toy import diagnostic

        return diagnostic(plan)
    from scripts.reasoning_binding_toy import local_tokenizer
    from scripts import reasoning_records_data as data
    from scripts import reasoning_records_wire as records

    public, _, annotations = data.bundle(plan, labels=False)
    report, _, _ = records.encode(local_tokenizer(plan), public, annotations, plan)
    check(report["public"] == first["fixtures"]["public"], "public_drift")
    check(report["structure"] == first["fixtures"]["structure"], "structure_drift")
    return report


def supervised(guard, args, *, script=__file__):
    env = os.environ | dict.fromkeys(THREAD_LIMITS, "1")
    env.update(RECORDS_PARENT=str(os.getpid()), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", RAYON_NUM_THREADS="1",
               HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", TOKENIZERS_PARALLELISM="false",
               CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    guard.check(launch=True)
    status = supervise(guard, ["colab-pool", "status", "--json"], env, 18)
    check("host" in status and "accounts" in status, "pool_status")
    guard.log.update(pool_checked_utc=now(), accounts_checked=len(status["accounts"]))
    stable = time.monotonic()
    while time.monotonic() < stable + 5:
        guard.check(launch=True)
        time.sleep(.05)
    guard.check(launch=True)
    guard.log["stable_seconds"] = time.monotonic() - stable
    check(guard.stop - time.monotonic() > 10, "remaining")
    flags = ["-B", "-S"] if args.stage in ("red", "fixture_check") else ["-B"]
    begin = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="p23-") as scratch:
        env["TMPDIR"] = scratch
        command = [sys.executable, *flags, script, *sys.argv[1:], "--worker"]
        result = supervise(guard, command, env, 8 if args.stage == "red" else 105)
    guard.log.update(worker_seconds=time.monotonic() - begin, result=result)
    check("failed" not in result, "worker_failure")
    guard.check()


def execute(args):
    red = args.stage == "red"
    spec = registered(args.pin, red=red)[0]
    check(re.fullmatch("[a-f0-9]{40}", args.freeze), "freeze")
    limits = dict(window_utc=spec["slots"][args.stage], pressure=1, minimum_gib={"launch": 9, "live": 7},
                  combined_mib=CAPS[args.stage])
    start, end = window(limits)
    check(start <= time.time() < end - 18, "slot")
    if not red:
        check_freeze(spec, args.pin, args.freeze)
        for previous in STAGES[:STAGES.index(args.stage)]:
            receipt(previous, args.pin, args.freeze)
    path = REGISTRY / ("red_continuation.json" if red else args.stage + ".json")
    check(WORK.resolve() == WORK and not path.exists() and not path.is_symlink(), "attempt")
    folder = WORK / args.pin / args.stage
    check(folder.resolve() == folder, "folder")
    folder.mkdir(parents=True, exist_ok=False)
    guard = Guard({"schema": limits}, args.pin, args.freeze)
    guard.log.update(stage=args.stage, limits=limits)
    try:
        supervised(guard, args)
        registered(args.pin, red=red)
        guard.check()
        guard.log["ok"] = True
    except Exception as exc:
        guard.log["stop"] = code(exc)
    guard.log["end_utc"] = now()
    save(folder / "guard.json", guard.log)
    save(path, guard.log)
    print(json.dumps({k: v for k, v in guard.log.items() if k != "result"}))
    print(json.dumps({k: v for k, v in guard.log.get("result", {}).items() if k != "source_sha256"}))
    return int(not guard.log["ok"])


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("red", *STAGES))
    parser.add_argument("--pin", required=True)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        try:
            print(json.dumps(worker(args), allow_nan=False))
        except Exception as exc:
            print(json.dumps({"failed": [failure(exc)]}))
        return 0
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
