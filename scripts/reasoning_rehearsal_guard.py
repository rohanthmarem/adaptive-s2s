import argparse
import io
import json
import os
import re
import subprocess
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from scripts import reasoning_binding_wire as wire
from scripts import reasoning_rehearsal as r
from scripts.reasoning_records_guard import CAPS, STAGES, Guard as BaseGuard, blob, code, now, read, save, supervised, window
from scripts.reasoning_records_guard import guarded as verified_guard

REGISTRY = ROOT / "experiments/reasoning/rehearsal"
WORK = ROOT / "out/reasoning/rehearsal"
SUITES = ("test_reasoning_rehearsal", "test_reasoning_rehearsal_reader", "test_reasoning_rehearsal_panels")
check = wire.check


def host_scope(lines, permit):
    chain = permit["pids"]
    check(len(set(chain)) == len(chain) == 3 and all(type(x) is int and x > 1 for x in chain)
          and permit["session"] == "listenerreply-" + permit["job"][:8]
          and wire.identity(permit["job"]) and permit["module"] == "scripts.run_v6_listener_reply", "permit")
    parents = dict(zip(chain, [permit["parent"], *chain[:-1]], strict=True))
    found = set()
    for line in lines:
        parts = line.split(None, 5)
        if len(parts) != 6:
            continue
        ident, parent, state, cpu, rss, command = parts
        if not ident.isdecimal():
            continue
        command = command.strip()
        pid = int(ident)
        if pid == os.getpid():
            continue
        if pid in parents:
            check(int(parent) == parents[pid] and state[0] in "SI" and float(cpu) <= 2 and int(rss) <= 160 * 1024,
                  "active_controller")
            if pid == chain[0]:
                check(command.endswith(" -B -u -m " + permit["module"] + " --launch"), "controller_parent")
            elif pid == chain[1]:
                check("colab-pool run --account auto --gpu T4" in command and
                      ("--session " + permit["session"] + " ") in command + " ", "controller_job")
            else:
                check("colab" in command and "exec" in command and permit["session"] in command.split(),
                      "controller_exec")
            found.add(pid)
            continue
        name = Path(command.split()[0]).name.lower()
        media = ("ffmpeg", "llama-server", "ollama", "whisper-cli", "mlx_lm")
        compute = ("scripts/", "scripts.", "encoder_v6/", "torch", "mlx", "train", "infer", "render")
        busy = (int(rss) >= 120 * 1024 or (float(cpu) >= 12 and any(x in command for x in compute))
                or any(x in command for x in ("scripts.run_v6_", "colab-pool run", "low_cpu.py", "renderer.py")))
        check(not any(x in name for x in media) and not ("python" in name and busy)
              and not ("colab" in name and "run" in command), "other_worker")
    check(found in (set(chain), set()), "controller_chain")
    return len(found)


class Guard(BaseGuard):
    def __init__(self, config, pin, freeze):
        super().__init__(config, pin, freeze)
        self.permit = registered(pin)[0]["controller"]
        self.previous = -1e9

    def check(self, launch=False, child=0):
        super().check(launch=launch, child=child)
        if launch and time.monotonic() - self.previous > 4:
            table = subprocess.run(["/bin/ps", "-axww", "-o", "pid=,ppid=,stat=,%cpu=,rss=,command="],
                                   stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
                                   timeout=2, check=True).stdout
            occupied = host_scope(table.splitlines(), self.permit)
            self.log.setdefault("verified_controller_counts", []).append(occupied)
            self.previous = time.monotonic()


def failure(exc):
    locations = []
    frame = exc.__traceback__
    while frame is not None:
        name = Path(frame.tb_frame.f_code.co_filename).name
        if name.startswith(("reasoning_rehearsal", "reasoning_links_", "reasoning_binding_", "reasoning_records_")):
            locations.append([name, frame.tb_lineno])
        frame = frame.tb_next
    return {"type": code(exc), "locations": locations}


def registered(pin):
    content = read(REGISTRY / "checks.json")
    check(blob(content) == pin, "registration")
    spec = wire.parse(content)
    hashes = {}
    for filename, expected in spec["source_git_blobs"].items():
        path = ROOT / filename
        check(path.is_relative_to(ROOT), "source_path")
        data = read(path)
        check(blob(data) == expected, "changed_source")
        hashes[filename] = wire.sha(data)
    plan = wire.parse(read(REGISTRY / "protocol.json"))
    check(spec["study"] == plan["study"] and all(CAPS[s] == c for s, c in plan["custody"]["local_preflight"].items()),
          "plan_guard")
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
    counts = log["verified_controller_counts"]
    check(len(counts) >= 2 and set(counts) <= {0, 3}, "controller_receipt")
    return verified_guard(log, stage)


def receipt(stage, pin, freeze=None):
    check(stage in STAGES, "stage")
    obj = wire.parse(read(REGISTRY / (stage + ".json")))
    check(obj["pin"] == pin and (freeze is None or obj["freeze"] == freeze), "wrong_freeze")
    return guarded(obj, stage)


def suite(count):
    sys.path.insert(0, str(ROOT / "tests"))
    tests = unittest.defaultTestLoader.loadTestsFromNames(SUITES)
    result = unittest.TextTestRunner(stream=io.StringIO()).run(tests)
    check(not {"numpy", "torch", "transformers", "mlx"}.intersection(sys.modules), "unexpected_import")
    if result.wasSuccessful():
        check(result.testsRun == count and not result.skipped and not result.expectedFailures
              and not result.unexpectedSuccesses, "test_count")
        return {"passed": result.testsRun}
    failures = []
    for case, detail in result.errors + result.failures:
        kind, _, reason = detail.splitlines()[-1].partition(": ")
        record = dict(case=case.id(), type=kind if re.fullmatch(r"[\w.]+", kind) else "unknown")
        if kind.endswith("Rejected") and re.fullmatch("[a-z_]{1,48}", reason):
            record["reason"] = reason
        record["locations"] = re.findall(r'/((?:test_)?reasoning_rehearsal\w*)\.py", line (\d+)', detail)
        failures.append(record)
    return {"failed": failures, "ran": result.testsRun, "registered": count}


def worker(args):
    check(os.environ.get("RECORDS_PARENT") == str(os.getppid()), "supervisor")
    spec, plan, hashes = registered(args.pin)
    for previous in STAGES[:STAGES.index(args.stage)]:
        receipt(previous, args.pin, args.freeze)
    if args.stage == "fixture_check":
        tests = suite(spec["tests"])
        if "failed" in tests:
            return tests
        from scripts import reasoning_rehearsal_data as data

        rows, keys = data.bundle(plan)
        fixtures = dict(public=r.validate_splits(rows, keys, plan), design=data.audit_design(rows, plan),
                        language=data.audit_language(), supervision={k: wire.pin(v) for k, v in keys.items()})
        return tests | {"source_sha256": hashes, "fixtures": fixtures}
    first = receipt("fixture_check", args.pin)
    check(first["source_sha256"] == hashes, "source_sha256")
    if args.stage == "toy":
        from scripts.reasoning_rehearsal_toy import diagnostic

        return diagnostic(plan)
    from scripts import reasoning_rehearsal_data as data
    from scripts.reasoning_binding_toy import local_tokenizer

    public = {s: data.build(s, plan, labels=False)[0] for s in r.SPLITS}
    pinned = first["fixtures"]["public"]
    check(all(wire.pin(rows) == pinned[s]["digest"] for s, rows in public.items()), "public_drift")
    tokens, packets = r.encode(local_tokenizer(plan), public, plan)
    return dict(public=pinned, tokens=tokens, design=data.audit_design(public, plan, packets))


def execute(args):
    spec = registered(args.pin)[0]
    check(re.fullmatch("[a-f0-9]{40}", args.freeze), "freeze")
    limits = dict(window_utc=spec["slots"][args.stage], pressure=1, minimum_gib={"launch": 9, "live": 7},
                  combined_mib=CAPS[args.stage])
    start, end = window(limits)
    check(start <= time.time() < end - 18, "slot")
    check_freeze(spec, args.pin, args.freeze)
    for previous in STAGES[:STAGES.index(args.stage)]:
        receipt(previous, args.pin, args.freeze)
    path = REGISTRY / (args.stage + ".json")
    check(WORK.resolve() == WORK and not path.exists() and not path.is_symlink(), "attempt")
    folder = WORK / args.pin / args.stage
    check(folder.resolve() == folder, "folder")
    folder.mkdir(parents=True, exist_ok=False)
    guard = Guard({"schema": limits}, args.pin, args.freeze)
    guard.log.update(stage=args.stage, limits=limits)
    try:
        supervised(guard, args, script=__file__)
        registered(args.pin)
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
    parser.add_argument("stage", choices=STAGES)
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
