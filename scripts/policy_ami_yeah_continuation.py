from __future__ import annotations

import argparse
import fcntl
import json
import os
import resource
import signal
import stat
import sys
import time
import unittest
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from scripts import policy_ami_yeah as study
from scripts import policy_ami_yeah_fit as original
from scripts import policy_ami_yeah_guard as guard
from scripts import policy_ami_yeah_run as runner
from scripts.policy_ami_yeah import floor, require

NAME = "P31-C1"
LIMITS = {"checks": [180, 90], "seal": [512, 300]}
CONFIG = runner.DIRECTORY / "continuation.json"
SOURCE = "scripts/policy_ami_yeah_continuation.py"
TEST = "tests/test_policy_ami_yeah_continuation.py"
MONITOR = "scripts/policy_ami_yeah_headers.py"
AUTHORITY = "5a407228ab1e8d98249850f89bb87788b615dc9d"
STOP = "efe8a08ff8437297426631d054ee352f7729733f"
EXPECTED = {"original": 44, "continuation": 14}
PRIOR = ("seal.host8.json", "seal.host9.json", "seal.reservation")
OUTPUTS = ("heads.npz", "predictions.npz")
RESERVATION = "seal.c1.reservation"


def location(frame):
    stack = []
    phase = "admission"
    while frame is not None:
        code = frame.f_code
        module = os.path.basename(code.co_filename)
        if module.startswith(("policy_ami_yeah", "reasoning_floor", "test_policy_ami_yeah")):
            if code.co_name in ("census", "verify_export", "extract", "fit_all", "prediction_arrays",
                                "checks", "save_new", "projection", "inventory") and phase == "admission":
                phase = code.co_name
            if code.co_name != "check":
                stack.append([module, code.co_name, frame.f_lineno])
        frame = frame.f_back
    return phase, stack[:10]


class Monitor(original.FitMonitor):
    def check(self, *args):
        if "guard_refusal" in self.record:
            raise SystemExit(self.record["guard_refusal"])
        try:
            super().check(*args)
        except SystemExit as exc:
            self.record["guard_refusal"] = str(exc)[:120]
            raise


class Probe:
    def __init__(self, measure, record):
        self.measure = measure
        self.record = record
        record.update(maxima_mib={}, by_operation_mib={}, sampled_peak_mib=0)

    def __call__(self, pid):
        stats = self.measure(pid)
        values = {
            "resident": stats.resident_bytes,
            "physical": stats.physical_bytes,
            "peak_physical": stats.peak_physical_bytes,
            "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        own = max(values.values())
        values["peak_child_rss"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        peak = (own + values["peak_child_rss"]) / 2**20
        phase, here = location(sys._getframe(1))
        report = self.record
        report["last_location"] = here
        maxima = report["maxima_mib"]
        for field, value in values.items():
            maxima[field] = max(maxima.get(field, 0), value / 2**20)
        current = max(stats.resident_bytes, stats.physical_bytes) / 2**20
        phases = report["by_operation_mib"]
        phases[phase] = max(current, phases.get(phase, 0))
        if peak > report["sampled_peak_mib"]:
            report.update(sampled_peak_mib=peak, peak_location=here)
        return stats


def untouched(root, inventory):
    require(set(inventory) == set(PRIOR + OUTPUTS), "wrong inventory")
    for name in OUTPUTS:
        require(inventory[name] == {"exists": False} and not os.path.lexists(root / name), "prior output")
    require(not os.path.lexists(root / RESERVATION), "continuation already reserved")
    for name in PRIOR:
        path = root / name
        info = path.lstat()
        require(stat.S_ISREG(info.st_mode), "unexpected original evidence path")
        require(inventory[name] == {"exists": True, "bytes": info.st_size, "sha256": floor.digest(path)},
                "changed original evidence")


def register(permit, raw, record):
    pins = runner.committed(permit, [CONFIG, SOURCE, TEST])
    pins.update(runner.committed(AUTHORITY, [runner.PERMIT, original.LAUNCHER]))
    pins.update(runner.committed(original.HEADERS, [MONITOR]))
    pins.update(runner.committed(original.REFUSAL, [runner.DIRECTORY / PRIOR[0]]))
    pins.update(runner.committed(STOP, [runner.DIRECTORY / PRIOR[1]]))
    require(sha256(raw).hexdigest() == pins[str(runner.PERMIT)], "changed admission")
    plan = json.loads(CONFIG.read_bytes())
    prior = plan["previous"]
    require(plan["id"] == NAME and plan["limits"] == LIMITS and
            plan["guard"]["retired"] == json.loads(raw)["retired"], "unregistered limits")
    require((prior["science"], prior["validated"], prior["first_stop"], prior["admission"], prior["second_stop"])
            == (original.FREEZE, original.CHECKS, original.REFUSAL, AUTHORITY, STOP), "unregistered lineage")
    record["lineage"] = pins
    record["sources"] = runner.sources(original.FREEZE)
    before = runner.previous(original.CHECKS, "checks", record)
    require(before["result"]["passed"] == EXPECTED["original"], "incomplete original tests")
    stops = []
    for name, cause in zip(PRIOR[:2], ("headroom", "memory"), strict=True):
        path = runner.DIRECTORY / name
        prior_stop = json.loads(path.read_bytes())
        require(prior_stop["freeze"] == original.FREEZE and not prior_stop["ok"]
                and prior_stop["stage"] == "seal" and prior_stop["stop"] == cause
                and pins[str(path)] == prior["inventory"][name]["sha256"], "wrong stop history")
        stops.append(prior_stop)
    require(stops[1]["sources"] == record["sources"] and stops[1]["checks_sha256"] == record["checks_sha256"]
            and stops[1]["peak_mib"] == plan["rationale_mib"]["observed_previous_peak"], "inconsistent stop")
    untouched(study.OUT, prior["inventory"])
    reservation = json.loads((study.OUT / PRIOR[-1]).read_bytes())
    require(reservation["freeze"] == original.FREEZE and reservation["stage"] == "seal"
            and stops[0]["finished"] < stops[1]["started"] <= reservation["start"] <= stops[1]["finished"],
            "reservation timing")
    record["original_reservation_sha256"] = prior["inventory"][PRIOR[-1]]["sha256"]


def validate_checks(previous, current):
    require(previous["stage"] == "checks" and previous["ok"] is True and previous["result"] == EXPECTED,
            "missing continuation tests")
    for key in ("continuation", "freeze", "permit", "lineage", "sources", "checks_sha256", "original_reservation_sha256"):
        require(previous[key] == current[key], "different test registration")
    require(previous["pressure"] == 1 and previous["growth_mib"] == previous["swapouts"] == 0
            and previous["minimum_launch_gib"] == 8 and previous["active_gib"] == 7
            and previous["minimum_gib"] >= 7 and previous["stable_seconds"] >= 5
            and 0 < previous["peak_mib"] < previous["cap_mib"] == LIMITS["checks"][0]
            and "guard_refusal" not in previous and "error" not in previous and previous["peak_location"]
            and set(previous["maxima_mib"]) == {"resident", "physical", "peak_physical", "peak_rss", "peak_child_rss"}
            and previous["scans"] >= 2 and previous["host_states"]
            and all(not row["remote_kib"] for row in previous["host_states"]), "invalid test conditions")


def checks():
    count = runner.checks()["passed"]
    suite = unittest.defaultTestLoader.loadTestsFromName(Path(TEST).stem)
    result = unittest.TextTestRunner(failfast=True).run(suite)
    counts = {"original": count, "continuation": result.testsRun}
    require(result.wasSuccessful() and not result.skipped and counts == EXPECTED, "continuation tests failed")
    return counts


def reserve(root, record):
    payload = {k: record[k] for k in ("continuation", "freeze", "permit", "checks_c1_sha256", "original_reservation_sha256")}
    payload.update(stage="seal", start=guard.now())
    path = root / RESERVATION
    with path.open("x") as fp:
        fp.write(floor.line(payload))
    record["reservation_sha256"] = floor.digest(path)


def make_packet(root, plan, record, seal):
    untouched(root, plan["previous"]["inventory"])
    reserve(root, record)
    result = seal()
    require(result["labels_opened"] == ["fit", "calibration"], "held references must remain closed")
    require(result["parameters_sha256"] == floor.digest(root / OUTPUTS[0])
            and result["predictions_sha256"] == floor.digest(root / OUTPUTS[1]), "incomplete packet")
    counts = {clock: [values[key] for key in plan["evaluation_fields"]]
              for clock, values in result["evaluation"].items()}
    require(counts == plan["evaluation"], "inconsistent evaluation coverage")
    return result


def continue_seal(check_proof, record):
    path = runner.DIRECTORY / "checks.c1.json"
    record["checks_c1_sha256"] = runner.committed(check_proof, [path])[str(path)]
    validate_checks(json.loads(path.read_bytes()), record)
    from scripts import policy_ami_yeah_seal as analysis

    require((analysis.PARAMETERS, analysis.PREDICTIONS) == tuple(study.OUT / name for name in OUTPUTS),
            "changed output names")
    return make_packet(study.OUT, json.loads(CONFIG.read_bytes()), record, analysis.seal)


@contextmanager
def capture(path, record):
    with path.open("x") as receipt:
        try:
            yield
        except BaseException as exc:
            record["error"] = type(exc).__name__
            if isinstance(exc, (ValueError, SystemExit)):
                record["stop"] = str(exc)[:120]
            raise
        finally:
            record["finished"] = guard.now()
            receipt.write(floor.line(record))


def report(record):
    summary = {k: v for k, v in record.items() if k not in ("sources", "lineage", "result", "last_location")}
    if not record["ok"]:
        summary["last_location"] = record.get("last_location")
    elif record["stage"] == "checks":
        summary["passed"] = record["result"]
    else:
        summary.update({k: record["result"][k] for k in ("parameters_sha256", "predictions_sha256",
                                                       "evaluation", "labels_opened", "fit_seconds", "total_seconds", "timing")})
    print(floor.line(summary), flush=True)


def run(stage, permit, start, end, check_proof=None):
    cap, limit = LIMITS[stage]
    require(sys.platform == "darwin" and floor.ROOT == Path.cwd(), "local Mac only")
    require(start <= time.time() < end - 10 and end - start <= limit, "outside approved window")
    require(bool(check_proof) == (stage == "seal"), "need registered synthetic proof for seal only")
    require(not {"torch", "numpy", "mlx", "transformers", "onnxruntime"} & sys.modules.keys(), "early imports")
    raw = runner.PERMIT.read_bytes()
    policy = json.loads(raw)
    require(policy["revision"] == "host9" and not policy["remote_groups"] and "remote_parent" not in policy, "permit")
    record = {"continuation": NAME, "stage": stage, "cap_mib": cap, "started": guard.now(),
              "from": start, "until": end, "ok": False, "freeze": original.FREEZE, "permit": permit,
              "minimum_launch_gib": 8, "active_gib": 7}
    path = study.OUT / f"{stage}.c1.json"
    try:
        with (study.OUT / "study.lock").open("a") as lock, capture(path, record):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            monitor = Monitor(cap, end, record, policy)
            monitor.usage = Probe(monitor.usage, record)
            os.environ.update(CUDA_VISIBLE_DEVICES="", PYTORCH_ENABLE_MPS_FALLBACK="0")
            monitor.ready()
            signal.signal(signal.SIGALRM, monitor.check)
            try:
                signal.setitimer(signal.ITIMER_REAL, 0.08, 0.08)
                register(permit, raw, record)
                result = checks() if stage == "checks" else continue_seal(check_proof, record)
                require(not {"torch", "mlx", "transformers", "onnxruntime"} & sys.modules.keys(), "non-CPU import")
                monitor.next_scan = 0
                monitor.check()
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            record.update(result=result, ok=True)
    finally:
        report(record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=LIMITS)
    parser.add_argument("--permit", required=True)
    parser.add_argument("--start", type=guard.utc, required=True)
    parser.add_argument("--end", type=guard.utc, required=True)
    parser.add_argument("--check-proof")
    run(**vars(parser.parse_args()))
