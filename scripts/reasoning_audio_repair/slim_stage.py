from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

from . import apple_runtime, slim_weights, stages, weight_header
from .common import CONFIG, PLAN, ROOT, WORK, Rejected, check_id, checkpoint, now, offline, require, seal, show
from .guard import git_blob, supervise, window
from .measure_asr import silent_runtime


CHECK = "check-slim"
REFERENCE = "slim-reference"
PARITY = "slim-parity"
BOUNDS = {CHECK: (150, 7, 5.5, 25), REFERENCE: (180, 7, 5.5, 60), PARITY: (3584, 10.5, 7, 120)}
PREVIOUS = {REFERENCE: CHECK, PARITY: REFERENCE}
BASE_TESTS = 20
TESTS = BASE_TESTS + 12


def pinned(path, digest):
    require(path.resolve() == path and path.is_relative_to(ROOT)
            and path.stat().st_size <= 2**20 and git_blob(path) == digest, "slim_pin")
    return json.loads(path.read_bytes(), object_pairs_hook=weight_header.unique)


def runtime_design(digest):
    design = pinned(CONFIG.with_name("slim_runtime.json"), digest)
    original = pinned(CONFIG.with_name("slim_design.json"), design["original"])
    update = pinned(CONFIG.with_name("slim_cpu_admission.json"), design["admission"])
    guard = Path(__file__).resolve().relative_to(ROOT)
    changed = [guard, guard.with_name("apple_runtime.py"), guard.with_name("test_apple_runtime.py")]
    expected = original["files"] | {str(path): design["files"][str(path)] for path in changed}
    require(design["files"] == expected and design["original"] == update["design"]
            and update["original_supervisor"] == original["files"][str(guard)]
            and design["bounds"][REFERENCE] == update["reference_bounds"]
            and design["bounds"][PARITY] == original["bounds"][PARITY]
            and design["bounds"][CHECK] == original["bounds"][CHECK]
            and design["header"] == original["header"], "runtime_scope")
    return design


def format_sources(files, changes):
    directory = Path(__file__).resolve().parent.relative_to(ROOT)
    revised = {str(directory / file) for file in ("slim_weights.py", "slim_stage.py")}
    fixture = str(directory / "test_slim_format.py")
    require(set(changes) == revised | {fixture} and revised <= files.keys() and fixture not in files,
            "format_scope")
    return files | changes


def format_design(record, design):
    amendment = pinned(CONFIG.with_name("slim_format.json"), record["format_fix"])
    charter = pinned(CONFIG.with_name("slim_load_only.json"), amendment["load_only"])
    stopped = pinned(CONFIG.with_name("slim_load_only_stop_114946.json"), amendment["failed_attempt"])
    require(stopped["load_only_registry"] == amendment["load_only"]
            and stopped["design"] == charter["design"] == record["design"]
            and stopped["guard"]["previous"] == charter["previous"]["receipt"]
            and stopped["guard"]["freeze"] == charter["dependency"]["supervisor"]
            and stopped["guard"]["ok"] is False and stopped["guard"]["failure"] == "ValueError"
            and charter["bounds"] == design["bounds"][PARITY]
            and amendment["tests"] == TESTS, "format_history")
    return format_sources(design["files"], amendment["files"]), charter


def format_fixture(record):
    link = record["format_fixture"]
    require(link["stage"] == CHECK and re.fullmatch(r"slim_slot_[a-z0-9_]+", link["record"]), "fixture_slot")
    spec = pinned(CONFIG.with_name(link["record"] + ".json"), link["pin"])
    proof = stages.guard_receipt(CHECK, link["pin"], link["receipt"])
    require(spec["stage"] == CHECK and spec["design"] == record["design"]
            and spec["format_fix"] == record["format_fix"] and proof["freeze"] == checkpoint(Path(__file__))
            and proof["report"] == {"tests": TESTS} and proof["previous"] is None
            and proof["max_pressure"] == 1 and proof["growth_mib"] == proof["new_swapouts"] == 0
            and proof["controller_count"] == 0, "format_fixture")


def registration(stage, name, digest, previous):
    require(re.fullmatch(r"slim_slot_[a-z0-9_]+", name) and re.fullmatch(r"[0-9a-f]{40}", digest), "slim_slot")
    record = pinned(CONFIG.with_name(name + ".json"), digest)
    design = runtime_design(record["design"])
    require(record["stage"] == stage and record["study"] == design["study"] == "P30"
            and record["controllers"] == [] and design["bounds"][stage] == list(BOUNDS[stage])
            and design["tests"] == BASE_TESTS and design["files"], "slim_design")
    files, charter = format_design(record, design)
    bounds = BOUNDS[stage]
    require(record["limits"]["minimum_gib"] == {"launch": bounds[1], "live": bounds[2]}
            and record["limits"]["combined_mib"] == bounds[0] and record["limits"]["worker_seconds"] == bounds[3],
            "admission_bounds")
    for item, expected in files.items():
        path = ROOT / item
        require(path.resolve() == path and path.is_relative_to(ROOT) and path.stat().st_size <= 2**20
                and git_blob(path) == expected, "source_pin")
    if stage == CHECK:
        require(previous is None, "unexpected_parent")
        return None, None, bounds, None
    link = record["previous"]
    require(link["receipt"] == previous and re.fullmatch(r"slim_slot_[a-z0-9_]+", link["record"]), "parent")
    prior = pinned(CONFIG.with_name(link["record"] + ".json"), link["pin"])
    proof = stages.guard_receipt(PREVIOUS[stage], link["pin"], previous)
    if stage == PARITY:
        require(link == charter["previous"] and proof["previous"] == charter["dependency"]["fixtures"]
                and proof["report"]["reference_pin"] == charter["dependency"]["reference"], "original_reference")
        format_fixture(record)
        supervisor = charter["dependency"]["supervisor"]
    else:
        require(prior["format_fix"] == record["format_fix"], "fixture_revision")
        supervisor = checkpoint(Path(__file__))
    require(prior["design"] == record["design"] and prior["stage"] == PREVIOUS[stage]
            and proof["freeze"] == supervisor and proof["max_pressure"] == 1
            and proof["new_swapouts"] == proof["growth_mib"] == proof["controller_count"] == 0, "parent_checks")
    status = record["status"]
    host = status["host"]
    require(status["ready"] and status["allocation"] is False and status["checked"] and status["exit_code"] == 0
            and status["accounts"] == ["FREE", "FREE"] and host["controllers"] == host["new_swapouts"] == 0
            and host["minimum_gib"] >= bounds[1] and host["growth_mib"] == 0 and host["pressure"] == 1,
            "status")
    header = design["header"]
    inventory = stages.guard_receipt("weight", header["pin"], header["receipt"])["report"]
    weight_header.validate(inventory)
    require(inventory["header_sha256"] == header["digest"], "header_identity")
    if stage == REFERENCE:
        require(proof["report"] == {"tests": TESTS}, "tests")
        return inventory, None, bounds, design["runtime"]
    require(proof["previous"] == prior["previous"]["receipt"], "reference_parent")
    validate(REFERENCE, proof["report"], inventory, None)
    return inventory, check_id(proof["report"]["reference_pin"]), bounds, design["runtime"]


def validate(stage, report, inventory, reference):
    keys = {"tensors", "bytes", "reference_ns", "checkpoint", "reference_pin"}
    if stage == PARITY:
        keys.update({"load_and_compare_ns", "metal_peak_bytes", "checkpoint_layout"})
        require(report["checkpoint_layout"] in ("blob", "snapshot")
                and report["reference_pin"] == reference and report["load_and_compare_ns"] > 0
                and report["metal_peak_bytes"] > 0, "comparison")
    require(set(report) == keys and report["tensors"] == inventory["text"]["tensors"]
            and report["bytes"] == inventory["postcast_payload_bytes"] and report["reference_ns"] > 0
            and report["checkpoint"] == next(iter(PLAN["decoder"]["weights"].values())), "slim_report")
    check_id(report["reference_pin"])


def worker(stage, inventory, reference, runtime):
    require(os.environ.get("P30_SLIM_OWNER") == str(os.getppid()) and stage in PREVIOUS, "supervisor")
    with silent_runtime(), apple_runtime.bound(runtime):
        if stage == REFERENCE:
            _, report = slim_weights.verify(inventory)
        else:
            from scripts.local_gpu import acquire_gpu

            with acquire_gpu("P30 tensor parity only"):
                import mlx.core as mx
                import torch

                torch.set_num_threads(1)
                require(mx.metal.is_available() and mx.default_device().type == mx.gpu, "metal_required")
                mx.set_cache_limit(64 * 1024**2)
                decoder, report = slim_weights.verify(inventory, reference)
                require(decoder is not None, "missing_decoder")
                mx.synchronize()
                report["metal_peak_bytes"] = int(mx.get_peak_memory())
        validate(stage, report, inventory, reference)
    show(report)


def run(args):
    inputs = (args.stage, args.record, args.pin, args.prior_receipt)
    inventory, reference, bounds, runtime = registration(*inputs)
    if args.worker:
        worker(args.stage, inventory, reference, runtime)
        return 0
    record = pinned(CONFIG.with_name(args.record + ".json"), args.pin)
    cap, launch_gib, live_gib, seconds = bounds
    limits = window(*record["window"], cap)
    limits["minimum_gib"] = {"launch": launch_gib, "live": live_gib}
    os.umask(0o077)
    env = {k: os.environ[k] for k in ("LANG", "LC_ALL", "PATH", "TZ", "TMPDIR") if k in os.environ}
    os.environ.clear()
    os.environ.update(env)
    offline()
    sys.path.insert(0, str(ROOT / "scripts"))
    from scripts.reasoning_styletalk_stage import Guard, code

    class SlimGuard(Guard):
        def check(self, launch=False, child=0):
            super().check(launch, child)
            require(self.log["growth_mib"] == self.log["new_swapouts"] == 0, "swap")
            if args.stage != CHECK:
                free = shutil.disk_usage(ROOT).free / 1024**3
                self.log["minimum_disk_gib"] = min(free, self.log.get("minimum_disk_gib", free))
                require(free >= 2, "disk_headroom")
            if launch and time.monotonic() - self.start >= 5:
                require(not stages.inspect_bounded([]), "controller")
                self.log["controller_count"] = 0
                stages.bound_worker(self, seconds, time.monotonic())

    watch = SlimGuard({"schema": limits}, args.pin, checkpoint(Path(__file__)))
    folder = WORK / "checks" / args.pin / args.stage
    require(folder.resolve() == folder, "output_redirect")
    folder.mkdir(parents=True)
    output = folder / "run.log"
    watch.log.update(stage=args.stage, limits=limits, previous=args.prior_receipt)
    command = [sys.executable, "-B", "-u", "-m"]
    if args.stage == CHECK:
        command.extend(["unittest", "-f", "scripts.reasoning_audio_repair.test_slim_weights",
                        "scripts.reasoning_audio_repair.test_apple_runtime",
                        "scripts.reasoning_audio_repair.test_slim_format"])
    else:
        os.environ["P30_SLIM_OWNER"] = str(os.getpid())
        command.extend(["scripts.reasoning_audio_repair.slim_stage", *sys.argv[1:], "--worker"])
    try:
        supervise(watch, command, output)
        registration(*inputs)
        require(output.stat().st_size <= 8192, "report_size")
        content = output.read_bytes()
        if args.stage == CHECK:
            require(f"Ran {TESTS} tests in ".encode() in content and content.strip().endswith(b"\nOK"), "tests")
            watch.log["report"] = {"tests": TESTS}
        else:
            report = json.loads(content, object_pairs_hook=weight_header.unique)
            validate(args.stage, report, inventory, reference)
            watch.log["report"] = report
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


def worker_failure(exc):
    kinds = (Rejected, ValueError, TypeError, RuntimeError, ImportError, FileNotFoundError, OSError, MemoryError,
             KeyError, AttributeError, SystemExit)
    kind = next((cls.__name__ for cls in kinds if isinstance(exc, cls)), "runtime")
    sites = ((globals(), "stage"), (vars(slim_weights), "weights"), (vars(apple_runtime), "runtime"),
             (vars(weight_header), "header"))
    where = "worker"
    frame = exc.__traceback__
    while frame is not None:
        for namespace, label in sites:
            if frame.tb_frame.f_globals is namespace:
                where = f"{label}_L{frame.tb_lineno}"
                break
        frame = frame.tb_next
    return f"{where}_{kind}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=BOUNDS)
    parser.add_argument("--record", required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--prior-receipt")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    try:
        return run(args)
    except (Exception, SystemExit) as exc:
        if args.worker:
            show({"rejected": worker_failure(exc)})
            return 1
        if isinstance(exc, SystemExit):
            raise
        reason = str(exc) if isinstance(exc, Rejected) else type(exc).__name__
        show({"rejected": reason if re.fullmatch("[a-zA-Z_0-9]+", reason) else "runtime"})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
