from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import sys
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType

ROOT = Path("experiments/decode/d18")
BASE = Path("scripts/decode_d18_launch.py")
BASE_SHA = "8c4f8d778546330b87d0b0027b1d35f8e314a9118aecd759ec156957b9876166"
CANDIDATE = Path("scripts/decode_d18_shadow.py")
TEST = Path("tests/test_decode_d18_shadow.py")
PREVIOUS = ROOT / "registration.json"
RED = ROOT / "shadow.red.r2.json"
GREEN = ROOT / "shadow.green.r2b.json"
SLOT = {"origin": "separate_explicit_go_utc", "duration_s": 120, "date": "2026-12-29"}
R1 = ROOT / "shadow.red.r1.json"
R1_RESULT = ROOT / "shadow.red.result.json"
R1_ATTEMPT = ROOT / "shadow.red.attempt.json"
RED_RESULT = ROOT / "shadow.red.r2.result.json"
RED_ATTEMPT = ROOT / "shadow.red.r2.attempt.json"
MODULES = {
    Path("scripts/decode_d18_shadow_guard.py"),
    TEST, Path("scripts/decode_d18_shadow_contract.py"), Path("scripts/decode_d18_guard.py"),
    Path("scripts/decode_live_asr_gamma/efficient/thread_count.py"),
}
INPUTS = {
    R1, R1_RESULT, R1_ATTEMPT,
    ROOT / "shadow.red.json", ROOT / "shadow.red.refusal.json",
    BASE, PREVIOUS, Path("scripts/decode_d18_shadow_checks.py"), Path("tests/test_decode_d18_cases.json"),
    ROOT / "proposal.json", *(ROOT / f"{stage}.{name}.json" for stage in ("synthetic", "metadata")
                              for name in ("attempt", "result")),
}


def require(condition):
    if not condition:
        raise ValueError("registration")


def window(release):
    require(re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", release))
    start = datetime.fromisoformat(release)
    require(start.date().isoformat() == SLOT["date"])
    return start, start + timedelta(seconds=SLOT["duration_s"])


def bootstrap():
    require(BASE.absolute() == BASE.resolve(strict=True))
    source = BASE.read_bytes()
    require(hashlib.sha256(source).hexdigest() == BASE_SHA)
    module = ModuleType("pinned_launcher")
    exec(compile(source, str(BASE), "exec", dont_inherit=True), vars(module))
    return module


def receipt(base, stage, pins, contents):
    attempt = ROOT / f"{stage}.attempt.json"
    result = ROOT / f"{stage}.result.json"
    start = base.parse(contents[attempt])
    report = base.parse(contents[result])
    require(report["attempt_sha256"] == pins[str(attempt)] and report["phase"] == report["step"] == stage
            and all(report[k] == v for k, v in start.items()) and report["registration_sha256"] == pins[str(PREVIOUS)]
            and report["passed"] is True and "stop" not in report
            and base.admit(stage, datetime.fromisoformat(start["start"])) > datetime.fromisoformat(report["end"]))
    if stage == "synthetic":
        base.prior_passed(report, start, pins[str(PREVIOUS)])
        require(report["counts"]["tests"] == 12)
    else:
        require(report["prior_sha256"] == pins[str(ROOT / "synthetic.result.json")])
    return report


def require_red(base, registration, pin, prior, green_begin):
    result = base.parse(base.locked(RED_RESULT, prior))
    attempt = base.parse(base.locked(RED_ATTEMPT, result["attempt_sha256"]))
    require(all(result[k] == v for k, v in attempt.items()))
    require(result["phase"] == "shadow.red.r2" and result["registration_sha256"] == pin
            and result["prior_sha256"] is None and result["expected_failure"] is True
            and result["passed"] is False and result["exit"] == 1 and "stop" not in result
            and result["counts"] == registration["red_counts"] and result["catalog_opens"] == 0
            and result["candidate_loaded"] is False and result["guard"]["stable_s"] >= 10
            and result["guard"]["growth_mib"] == 0 and result["guard"]["swapouts"] == result["guard"]["initial_swapouts"])
    start, stop = window(attempt["release"])
    end = datetime.fromisoformat(result["end"])
    require(start <= datetime.fromisoformat(attempt["start"]) < end < stop and end <= green_begin)
    require(result["step"] == "checks" and result["ordered_ids_sha256"] == registration["ordered_ids_sha256"])
    guard = result["guard"]
    for index, record in enumerate((guard["preflight"], guard)):
        require(record["min_free_inactive_gib"] >= registration["guard"]["free_inactive_gib"][index]
                and record["min_free_plus_file_backed_gib"] >= registration["guard"]["free_plus_file_backed_gib"][index]
                and record["min_free_swap_mib"] >= 800 and 0 < record["peak_bytes"] < 96 * 2**20
                and record["pressure"] == record["threads"] == 1)


def checks(stage, registration, report, data):
    from scripts import decode_d18_shadow_contract as contract
    from tests.test_decode_d18_shadow import ShadowCases

    panel = contract.Panel.from_receipt(report)
    require(panel.ordered == registration["ordered_ids_sha256"])
    data["ordered_ids_sha256"] = panel.ordered
    if stage == "red":
        ShadowCases.factory = None
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ShadowCases)
    require(suite.countTestCases() == registration["test_cases"])
    result = unittest.TestResult()
    result.failfast = True
    suite.run(result)
    data["counts"] = {
        "tests": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
        "skipped": len(result.skipped),
    }
    if result.failures or result.errors:
        first, _ = (result.failures or result.errors)[0]
        data["first_failure_sha256"] = hashlib.sha256(first.id().encode()).hexdigest()
    data["candidate_loaded"] = "scripts.decode_d18_shadow" in sys.modules
    require(data["candidate_loaded"] == (stage == "green") and not result.skipped and not result.expectedFailures)
    if stage == "red":
        require(data["counts"] == registration["red_counts"])
        case, _ = result.failures[0]
        require(case._testMethodName == "test_02_positive_overlap"
                and case.observation == contract.Credit("no_observer"))
        data["expected_failure"] = True
    else:
        require(result.wasSuccessful() and result.testsRun == registration["test_cases"])
        data["vectors"] = len(ShadowCases.cases["cases"])
        data["passed"] = True


def run(stage, pin, release, prior):
    start = datetime.now(UTC)
    begin, end = window(release)
    require(begin <= start < end and sys.platform == "darwin" and sys.flags.isolated and sys.flags.no_site
            and sys.dont_write_bytecode and os.getpriority(os.PRIO_PROCESS, 0) == 19
            and Path(__file__).absolute() == Path("scripts/decode_d18_shadow_checks.py").absolute()
            and not any(k.startswith("DYLD_") and v for k, v in os.environ.items())
            and re.fullmatch("[0-9a-f]{64}", pin)
            and (prior is None if stage == "red" else re.fullmatch("[0-9a-f]{64}", prior or "")))
    base = bootstrap()
    signal.signal(signal.SIGTERM, base.interrupt)
    phase = "shadow." + stage + ".r2"
    attempt = ROOT / f"{phase}.attempt.json"
    result = ROOT / f"{phase}.result.json"
    require(not attempt.exists() and not result.exists())
    os.umask(0o077)
    access = base.Access(phase)
    allowed = INPUTS | MODULES | {RED}
    if stage == "green":
        allowed.update({GREEN, CANDIDATE, RED_ATTEMPT, RED_RESULT})
    access.readable = {path.absolute() for path in allowed}
    sys.addaudithook(access)
    data = {"phase": phase, "start": start.isoformat(), "registration_sha256": pin, "prior_sha256": prior}
    data["release"] = release
    data["attempt_sha256"] = base.save(attempt, data)
    data.update(passed=False, guard={}, step="pins", expected_failure=False, exit=75)
    guard = None
    try:
        red_pin = pin
        if stage == "green":
            extension = base.parse(base.locked(GREEN, pin))
            require(extension["phase"] == phase and extension["slot"] == SLOT)
            red_pin = extension["red_sha256"]
        registration = base.parse(base.locked(RED, red_pin))
        pins = registration["files"].copy()
        if stage == "green":
            require(extension["prior_result_sha256"] == prior)
            pins["scripts/decode_d18_shadow_checks.py"] = extension["launcher_sha256"]
        require(registration["slots"] == {"red": SLOT, "green": SLOT} and registration["id"] == "D18-SHADOW"
                and set(pins) == {str(p) for p in MODULES | INPUTS} and pins[str(BASE)] == BASE_SHA)
        blobs = {p: base.locked(p, pins[str(p)]) for p in MODULES}
        sources = base.PinnedSources(blobs)
        sys.meta_path.insert(0, sources)
        from scripts.decode_d18_shadow_guard import LIMITS, Guard, Mac

        require(registration["guard"] == LIMITS)
        if stage == "green":
            require(extension["free_plus_file_backed_gib"] == [4, 3.75])
            LIMITS["free_plus_file_backed_gib"] = extension["free_plus_file_backed_gib"]
        data["step"] = "preflight"
        guard = Guard(Mac(), end, data["guard"])
        guard.start()
        data["step"] = "receipts"
        contents = {p: base.locked(p, pins[str(p)]) for p in INPUTS}
        original = base.parse(contents[ROOT / "shadow.red.json"])
        require(all(registration[key] == value for key, value in original.items()
                    if key not in {"slots", "guard", "files", "commands"}))
        require(all(pins[path] == value for path, value in original["files"].items()
                    if path != "scripts/decode_d18_shadow_checks.py"))
        refused = base.parse(contents[R1_RESULT])
        require(refused["registration_sha256"] == pins[str(R1)] and refused["attempt_sha256"] == pins[str(R1_ATTEMPT)]
                and refused["step"] == "preflight" and refused["stop"]["guard"] == "file_backed_gib"
                and refused["exit"] == 75 and "counts" not in refused and refused["catalog_opens"] == 0)
        receipt(base, "synthetic", pins, contents)
        metadata = receipt(base, "metadata", pins, contents)
        if stage == "green":
            require_red(base, registration, red_pin, prior, begin)
            code = base.locked(CANDIDATE, extension["candidate_sha256"])
            sources.modules["scripts.decode_d18_shadow"] = (CANDIDATE, code)
        data["step"] = "checks"
        checks(stage, registration, metadata, data)
        guard.sample()
        require(access.catalog_opens == 0)
        data["exit"] = 1 if stage == "red" else 0
    except BaseException as error:
        frame = error.__traceback__
        while frame.tb_next:
            frame = frame.tb_next
        data.update(exit=75, passed=False, expected_failure=False)
        data["stop"] = {"error": type(error).__name__, "line": frame.tb_lineno, "function": frame.tb_frame.f_code.co_name}
        if type(error).__name__ == "Halt":
            data["stop"]["guard"] = str(error)
    finally:
        if guard is not None:
            guard.stop()
        data.update(catalog_opens=access.catalog_opens, end=datetime.now(UTC).isoformat())
        digest = base.save(result, data)
        print(json.dumps({"result_sha256": digest, **data}, sort_keys=True))
    return data["exit"]


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5) or sys.argv[1] not in ("--go-red", "--go-green"):
        raise SystemExit(64)
    raise SystemExit(run(sys.argv[1].removeprefix("--go-"), sys.argv[2], sys.argv[3],
                         sys.argv[4] if len(sys.argv) == 5 else None))
