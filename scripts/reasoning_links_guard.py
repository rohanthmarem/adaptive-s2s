import argparse
import io
import json
import os
import re
import sys
import tempfile
import time
import unittest
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from scripts import reasoning_binding_wire as wire
from scripts import reasoning_links_wire as links
from scripts.reasoning_requests_guard import Guard, THREAD_LIMITS, supervise
from scripts.reasoning_styletalk_stage import code as guard_code, window
from scripts.reasoning_links_data import audit, fixtures

REGISTRY = ROOT / "experiments/reasoning/links"
WORK = ROOT / "out/reasoning/links"
STAGES = ("fixture_check", "toy", "tokenizer")
CAPS = dict(zip(STAGES, (155, 600, 950), strict=True))


def code(exc):
    return str(exc) if isinstance(exc, wire.Rejected) else guard_code(exc)


def failure(exc):
    source = []
    frame = exc.__traceback__
    while frame is not None:
        name = Path(frame.tb_frame.f_code.co_filename).name
        if name.startswith(("reasoning_links_", "reasoning_binding_")):
            source.append([name, frame.tb_lineno])
        frame = frame.tb_next
    return {"type": code(exc), "locations": source}


def now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def save(path, obj):
    with path.open("xb") as out:
        out.write(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n")


def read(path):
    wire.check(path.resolve() == path and path.is_file(), "path")
    return path.read_bytes()


def blob(data):
    return wire.hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def registered(pin):
    data = read(REGISTRY / "checks.json")
    wire.check(blob(data) == pin, "registration")
    spec = wire.parse(data)
    sources = {}
    for name, expected in spec["source_git_blobs"].items():
        contents = read(ROOT / name)
        wire.check(blob(contents) == expected, "changed_source")
        sources[name] = wire.sha(contents)
    plan = wire.parse(read(REGISTRY / "protocol.json"))
    contract = wire.parse(read(REGISTRY / "author.json"))
    wire.check(blob(read(REGISTRY / "author.json")) == plan["author_contract"]["blob"], "fixture_contract")
    return spec, plan, contract, sources


def receipt(stage, pin, freeze=None):
    obj = wire.parse(read(REGISTRY / (stage + ".json")))
    wire.check(obj["pin"] == pin and obj["stage"] == stage and obj["ok"] is True, "receipt")
    wire.check(freeze is None or obj["freeze"] == freeze, "wrong_freeze")
    wire.check(obj["max_pressure"] == 1 and obj["growth_mib"] == obj["new_swapouts"] == 0
               and obj["min_gib"] >= 7 and obj["peak_mib"] <= CAPS[stage] and obj["samples"] >= 5
               and obj["stable_seconds"] >= 5, "guard_receipt")
    wire.check(stage == "fixture_check" or "pool_checked_utc" in obj, "preflight_missing")
    return obj["result"]


def authorized_splits():
    return {s: fixtures(s, include_key=False)[0] for s in ("train", "calibration", "dev")}


def worker(args):
    wire.check(os.environ.get("LINKS_PARENT") == str(os.getppid()), "supervisor")
    spec, plan, contract, hashes = registered(args.pin)
    for previous in STAGES[:STAGES.index(args.stage)]:
        receipt(previous, args.pin, args.freeze)
    if args.stage == "fixture_check":
        sys.path.insert(0, str(ROOT / "tests"))
        suite = unittest.defaultTestLoader.loadTestsFromName("test_reasoning_links")
        result = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
        wire.check(all(module not in sys.modules for module in ("torch", "transformers", "numpy", "mlx")), "import")
        if not result.wasSuccessful():
            failures = []
            for case, detail in result.errors + result.failures:
                kind, _, reason = detail.splitlines()[-1].partition(": ")
                record = {"case": case.id(), "type": kind if re.fullmatch(r"[\w.]+", kind) else "unknown"}
                if kind.endswith("Rejected") and re.fullmatch("[a-z_]{1,48}", reason):
                    record["reason"] = reason
                failures.append(record)
            return {"failed": failures}
        wire.check(result.testsRun == spec["tests_min"] and not result.skipped, "test_count")
        return {"passed": result.testsRun, "source_sha256": hashes, "fixtures": audit(plan)}
    from scripts import reasoning_links_toy as mock

    wire.check(receipt("fixture_check", args.pin)["source_sha256"] == hashes, "source_sha256")
    if args.stage == "toy":
        custody = mock.custody(plan)
        return mock.diagnostic(plan) | {"custody": custody}
    tok = mock.local_tokenizer(plan)
    graph = fixtures("train", include_key=False)[2]
    report, _, _ = links.encode(tok, contract["prompt"], authorized_splits(), graph, plan)
    fixtures_record = receipt("fixture_check", args.pin)["fixtures"]
    wire.check(report["structure"]["sha256"] == fixtures_record["train"]["structure"]["sha256"],
               "graph_drift")
    for name, counts in report["public"].items():
        wire.check(counts.items() <= fixtures_record[name].items(), "fixture_change")
    return report


def supervised(guard, args, *, script=__file__):
    env = os.environ | dict.fromkeys(THREAD_LIMITS, "1")
    env.update(LINKS_PARENT=str(os.getpid()), PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", RAYON_NUM_THREADS="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
               HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    if args.stage != "fixture_check":
        guard.check(launch=True)
        status = supervise(guard, ["colab-pool", "status", "--json"], env, 18)
        wire.check("host" in status and "accounts" in status, "pool_status")
        guard.log.update(pool_checked_utc=now(), accounts_checked=len(status["accounts"]))
    stable = time.monotonic()
    while time.monotonic() < stable + 5:
        guard.check(launch=True)
        time.sleep(.05)
    guard.check(launch=True)
    guard.log.update(stable_seconds=time.monotonic() - stable)
    wire.check(guard.stop - time.monotonic() > 12, "remaining")
    flags = ["-B", "-S"] if args.stage == "fixture_check" else ["-B"]
    command = [sys.executable, *flags, script, *sys.argv[1:], "--worker"]
    begin = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="p21-") as scratch:
        env["TMPDIR"] = scratch
        value = supervise(guard, command, env, 75 if args.stage in ("tokenizer", "stage") else 45)
    guard.log.update(worker_seconds=time.monotonic() - begin, result=value)
    wire.check("failed" not in value, "worker_failure")
    guard.check()
    return value


def execute(args):
    spec = registered(args.pin)[0]
    wire.check(re.fullmatch("[a-f0-9]{40}", args.freeze), "freeze")
    limits = dict(window_utc=spec["slots"][args.stage], pressure=1, minimum_gib={"launch": 9, "live": 7},
                  combined_mib=CAPS[args.stage])
    start, end = window(limits)
    wire.check(start <= time.time() < end - 15, "slot")
    for previous in STAGES[:STAGES.index(args.stage)]:
        receipt(previous, args.pin, args.freeze)
    path = REGISTRY / (args.stage + ".json")
    wire.check(not path.exists() and WORK.resolve() == WORK, "attempt")
    folder = WORK / args.pin / args.stage
    folder.mkdir(parents=True, exist_ok=False)
    guard = Guard({"schema": limits}, args.pin, args.freeze)
    guard.log.update(stage=args.stage, limits=limits)
    try:
        supervised(guard, args)
        registered(args.pin)
        guard.check()
        guard.log["ok"] = True
    except Exception as exc:
        guard.log["stop"] = code(exc)
    guard.log["end_utc"] = now()
    save(folder / "guard.json", guard.log)
    save(path, guard.log)
    print(json.dumps({k: v for k, v in guard.log.items() if k != "result"}))
    result = {k: v for k, v in guard.log.get("result", {}).items() if k != "source_sha256"}
    print(json.dumps(result))
    return int(not guard.log["ok"])


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        try:
            print(json.dumps(worker(args)))
        except Exception as exc:
            print(json.dumps({"failed": [failure(exc)]}))
        return 0
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
