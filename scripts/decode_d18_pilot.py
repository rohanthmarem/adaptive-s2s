from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import resource
import signal
import stat
import sys
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType

if __name__ == "__main__":
    sys.path.append(str(Path.cwd()))

from scripts import decode_d18_compare as compare
from scripts.decode_d18_inputs import Scope, prepare, verified_block
from scripts.decode_d18_launch import ROOT, interrupt, locked, parse, save
from scripts.decode_d18_pilot_guard import Refused, require
from scripts.decode_d18_shadow_contract import Panel, fingerprint
from scripts.decode_d18_supervision import Supervisor

LAUNCHER = Path("scripts/decode_d18_pilot.py")
REGISTRATION = ROOT / "worker.registration.json"
CONTROLLERS = ROOT / "pilot.controllers.json"
DESIGN = ROOT / "pilot.registration.json"
INPUTS = ROOT / "input.plan.json"
GRANT = ROOT / "pilot.measurement.slot.json"
WALL = {"synthetic": 120, "preparation": 120, "measurement": 480}
CAP = {"synthetic": 512, "preparation": 400, "measurement": 3072}
PREVIOUS = {"preparation": "synthetic", "measurement": "preparation"}


def slot(release, stage, now):
    require(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", release) and stage in WALL, "slot")
    start = datetime.fromisoformat(release)
    deadline = start + timedelta(seconds=WALL[stage])
    require(start <= now < deadline, "outside_slot")
    return deadline


def failure(error):
    trace = error.__traceback__
    while trace.tb_next:
        trace = trace.tb_next
    result = {"type": type(error).__name__, "line": trace.tb_lineno,
              "module": Path(trace.tb_frame.f_code.co_filename).name}
    if isinstance(error, Refused) and re.fullmatch("[a-z0-9_]{1,48}", str(error)):
        result["reason"] = str(error)
    return result


def path(stage, name):
    return ROOT / f"pilot.{stage}.{name}.json"


def validate_prior(data, stage, registration, start):
    require(data["stage"] == stage and data["passed"] is True and data["exit"] == 0 and "stop" not in data
            and data["registration_sha256"] == registration, "prior_status")
    begin, end = map(datetime.fromisoformat, (data["start"], data["end"]))
    require(begin < end <= start and end < slot(data["release"], stage, begin), "prior_time")
    guard = data["guard"]
    first = guard["preflight"]
    require(guard["stable_s"] >= 10 and guard["launches"] == 1 and guard["pressure"] == 1
            and guard["growth_mib"] == 0 and guard["swapouts"] == guard["initial_swapouts"]
            and 0 < guard["peak_bytes"] < CAP[stage] * 2**20 and guard["min_free_swap_mib"] >= 800
            and first["min_free_inactive_gib"] >= 9.9 and first["min_file_backed_gib"] >= 5.3
            and guard["min_free_inactive_gib"] >= 8.9 and guard["min_file_backed_gib"] >= 4, "prior_resources")


def predecessor(reg, record):
    previous = None
    stage = record["stage"]
    pin = record["prior_sha256"]
    start = datetime.fromisoformat(record["start"])
    while stage in PREVIOUS:
        stage = PREVIOUS[stage]
        data = parse(locked(path(stage, "result"), pin))
        attempt = parse(locked(path(stage, "attempt"), data["attempt_sha256"]))
        require(all(data[key] == value for key, value in attempt.items()), "prior_attempt")
        validate_prior(data, stage, record["registration_sha256"], start)
        require(data["release"] == reg["starts"][stage], "prior_slot")
        if stage == "synthetic":
            require(data["data"] == {"tests": sum(reg["suites"].values()), "failures": 0, "errors": 0,
                                     "skipped": 0, "catalog_opens": 0}, "prior_checks")
        else:
            require(data["data"]["windows"] == 24 and data["data"]["catalog_opens"] == 1
                    and not any(data["data"]["zero"].values()), "prior_inputs")
        if previous is None:
            previous = data["data"]
        start, pin = datetime.fromisoformat(data["start"]), data["prior_sha256"]
    require(pin is None, "prior_chain")
    return previous


def verify(pins):
    for name, expected in pins.items():
        source = Path(name)
        require(not source.is_absolute() and source.parts[0] in {"scripts", "src", "tests", "experiments"}
                and source.absolute() == source.resolve(strict=True), "pin_scope")
        with source.open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == expected, "source_pin")


def registered(record):
    reg = parse(locked(REGISTRATION, record["registration_sha256"]))
    require(reg["id"] == "D18-CPU-WORKER" and reg["cap_mib"] == CAP and reg["wall_s"] == WALL, "registration")
    inputs = parse(locked(INPUTS, reg["files"][str(INPUTS)]))
    study = parse(locked(DESIGN, inputs["prior_sha256"][str(DESIGN)]))
    require(study["attempts"] == 1 and study["retries"] == 0 and study["guard"] == reg["guard"]
            and study["promotion"] is False and reg["controllers_absent"], "study")
    verify(inputs["prior_sha256"])
    verify(study["files"])
    verify(inputs["source_snapshot"])
    verify(reg["files"])
    stage = record["stage"]
    grant = None
    if stage == "measurement":
        grant = parse(locked(GRANT, record["grant_sha256"]))
        require(all(grant[key] == record[key] for key in ("registration_sha256", "prior_sha256", "release"))
                and grant["status_checked"] is True and grant["cpu_only"] is True
                and fingerprint(grant["status_sha256"]), "pilot_grant")
        verify(grant["files"])
    else:
        require(record["grant_sha256"] is None and reg["starts"][stage] == record["release"], "stage_go")
    previous = predecessor(reg, record)
    return reg, study, parse((ROOT / "proposal.json").read_bytes()), previous, grant


def checks(reg, emit):
    suite = unittest.TestSuite()
    for module, size in reg["suites"].items():
        tests = unittest.defaultTestLoader.loadTestsFromModule(importlib.import_module(module))
        require(tests.countTestCases() == size, "test_count")
        suite.addTests(tests)
    result = unittest.TestResult()
    result.failfast = True
    suite.run(result)
    counts = {"tests": result.testsRun, "failures": len(result.failures),
              "errors": len(result.errors), "skipped": len(result.skipped)}
    if not result.wasSuccessful() or result.skipped or result.expectedFailures:
        first = (result.failures or result.errors or result.skipped or result.expectedFailures)[0]
        emit("checks_failed", counts | {"case": first[0].id()})
        raise Refused("checks_failed")
    require(result.testsRun == sum(reg["suites"].values()), "incomplete_checks")
    return counts


def exclude_training_frontend():
    def unavailable(name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise Refused("excluded_loader")

    key = "scripts.v6_map_audio"
    require(key not in sys.modules and "scripts.maptask_download" not in sys.modules, "loaded_training_frontend")
    module = ModuleType(key)
    module.__getattr__ = unavailable
    sys.modules[key] = module
    sys.modules["scripts"].v6_map_audio = module


def verify_runtime(whisper):
    import base64
    from importlib.metadata import distribution, version

    import decode_live_asr_assets as assets

    from scripts.decode_live_asr_gamma.empty.design import SPEC as history
    from scripts.decode_live_asr_gamma.zero.plan import HOME, SPEC, source

    require(Path.home() == HOME.resolve(strict=True) and (Path(os.environ["HF_HOME"]) / "hub").resolve(strict=True)
            == (HOME / ".cache/huggingface/hub").resolve(strict=True), "isolated_home")
    require(whisper.name == SPEC["whisper_revision"] and whisper.parent.parent.name
            == "models--Systran--faster-whisper-base.en", "fallback_revision")
    require(all(version(key) == pin for key, pin in history["packages"].items()), "packages")
    assets.verify()
    for name, encoded in history["vad"].items():
        target = distribution("faster-whisper").locate_file("faster_whisper/" + name)
        require(source.digest(target) == base64.urlsafe_b64decode(encoded + "=").hex(), "vad")
    require(all(source.digest(whisper / name) == pin for name, pin in SPEC["whisper"].items()), "whisper")
    require(all(source.digest(Path(name)) == pin for name, pin in SPEC["timing"].items()), "gamma")


def child(stage, attempt_sha, index, target, origin):
    fd = int(target)
    require(stat.S_ISFIFO(os.fstat(fd).st_mode), "channel")

    def emit(kind, data):
        message = memoryview((json.dumps([kind, data], separators=(",", ":"), allow_nan=False) + "\n").encode())
        while message:
            sent = os.write(fd, message)
            require(sent > 0, "ipc")
            message = message[sent:]

    try:
        record = parse(locked(path(stage, "attempt"), attempt_sha))
        require(record["stage"] == stage and record["supervisor"] == os.getppid()
                and not path(stage, "result").exists() and os.getpgrp() == os.getpid(), "parent")
        slot(record["release"], stage, datetime.now(UTC))
        reg, study, proposal, previous, grant = registered(record)
        scope = Scope(stage)
        sys.addaudithook(scope)
        sys.path.extend([str(Path.cwd() / "scripts"), str(Path.cwd() / "src")])
        if stage == "synthetic":
            data = checks(reg, emit)
        elif stage == "preparation":
            data = prepare(scope, study, proposal)
        else:
            exclude_training_frontend()
            from scripts.decode_d18_paced import measure

            block, arm = study["pacing"]["fresh_process_order"][int(index)]
            rows = verified_block(scope, study, proposal, previous, block)
            whisper = Path(grant["whisper"])
            require(whisper.is_dir() and set(grant["assets"]), "runtime")
            for location, pin in grant["assets"].items():
                with Path(location).open("rb") as stream:
                    require(hashlib.file_digest(stream, "sha256").hexdigest() == pin, "asset")
            os.environ.update(HOME=grant["isolated_home"], HF_HOME=grant["hf_home"])
            site = Path(sys.executable).parent.parent / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
            sys.path.append(str(site / "site-packages"))
            verify_runtime(whisper)
            data = measure(study, block, arm, rows, whisper, int(origin), emit)
        require(scope.catalog_opens == int(stage != "synthetic"), "catalog_count")
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < CAP[stage] * 2**20, "child_peak")
        slot(record["release"], stage, datetime.now(UTC))
        emit("complete", data | {"catalog_opens": scope.catalog_opens})
        return 0
    except BaseException as error:
        emit("failure", failure(error))
        return 75
    finally:
        os.close(fd)


class Study:
    def __init__(self, report, study):
        self.report = report
        self.order = study["pacing"]["fresh_process_order"]
        self.panel = Panel.from_receipt(parse((ROOT / "metadata.result.json").read_bytes()))
        self.rows = {}
        self.cpu = {"stock": 0, "tap": 0}
        self.proof = self.runtime = None

    def receive(self, index, operation, key, values):
        if key in ("checks_failed", "failure"):
            self.report[key] = values
            raise Refused("child_failure")
        if key == "complete":
            operation["result"] = values
            return
        require(self.report["stage"] == "measurement", "payload")
        block, arm = self.order[index]
        if key == "startup":
            require("startup" not in operation and self.proof in (None, values["warmup_proof"]), "startup")
            self.proof = values["warmup_proof"]
            operation["startup"] = values
            return
        require(key == "window" and "startup" in operation and values["block"] == block, "window")
        position = operation["received"] + (12 if block == "B" else 0)
        pair = self.rows.setdefault(position, {})
        require(arm not in pair and operation["received"] < 12, "duplicate")
        compare.validate(values, arm == "tap")
        pair[arm] = values
        operation["received"] += 1
        if len(pair) == 2:
            compare.pair(pair["stock"], pair["tap"])

    def run(self, supervisor, stage):
        operations = self.report["operations"]
        for index in range(len(self.order) if stage == "measurement" else 1):
            operation = {"received": 0}
            operations.append(operation)
            data = supervisor.launch(
                [str(LAUNCHER), "--worker", stage, self.report["attempt_sha256"], str(index)],
                lambda k, d: self.receive(index, operation, k, d),
            )
            operation.update(data)
            result = operation.pop("result")
            if stage != "measurement":
                return result
            block, arm = self.order[index]
            require(operation["received"] == result["windows"] == 12 and data["cpu_s"] > 0
                    and self.runtime in (None, result["runtime"]), "worker_totals")
            self.cpu[arm] += data["cpu_s"]
            self.runtime = result["runtime"]
            operation.update(block=block, arm=arm, **result)
        pairs = [(self.rows[i]["stock"], self.rows[i]["tap"]) for i in range(24)]
        return compare.aggregate(self.panel, pairs, self.cpu)


def run(stage, registration, release, prior=None, grant=None):
    start = datetime.now(UTC)
    deadline = slot(release, stage, start)
    require(fingerprint(registration) and (fingerprint(prior) if stage in PREVIOUS else prior is None)
            and (fingerprint(grant) if stage == "measurement" else grant is None), "arguments")
    attempt, result = path(stage, "attempt"), path(stage, "result")
    require(not attempt.exists() and not result.exists(), "attempt")
    data = {
        "stage": stage, "registration_sha256": registration, "release": release, "start": start.isoformat(),
        "prior_sha256": prior, "grant_sha256": grant, "supervisor": os.getpid(),
    }
    data["attempt_sha256"] = save(attempt, data)
    data.update(passed=False, step="registration", exit=75, operations=[])
    try:
        _, study, _, _, _ = registered(data)
        data["step"] = "admission"
        spec = parse(locked(CONTROLLERS, study["files"][str(CONTROLLERS)]))
        supervisor = Supervisor(deadline, CAP[stage], spec)
        data["guard"] = supervisor.guard
        supervisor.preflight()
        data["step"] = "payload"
        values = Study(data, study).run(supervisor, stage)
        supervisor.sample(active=True)
        slot(release, stage, datetime.now(UTC))
        data.update(passed=True, exit=0, data=values)
    except BaseException as error:
        data["stop"] = failure(error)
        if stage == "measurement":
            data.update(invalid_study=True, valid_windows=0, total_credit_ms=0, promotion=False)
    data["end"] = datetime.now(UTC).isoformat()
    sealed = save(result, data)
    print(json.dumps({k: v for k, v in data.items() if k != "data"} | {"result_sha256": sealed}))
    return data["exit"]


def main():
    require(sys.platform == "darwin" and sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
            and Path(__file__).absolute() == LAUNCHER.absolute() and os.getpriority(os.PRIO_PROCESS, 0) == 19
            and not any(k.startswith("DYLD_") and v for k, v in os.environ.items()), "process")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    signal.signal(signal.SIGTERM, interrupt)
    option, *args = sys.argv[1:]
    if option == "--worker":
        return child(*args)
    stage = option.removeprefix("--go-")
    require(option == "--go-" + stage and stage in WALL and len(args) == list(WALL).index(stage) + 2, "stage")
    return run(stage, *args)


if __name__ == "__main__":
    raise SystemExit(main())
