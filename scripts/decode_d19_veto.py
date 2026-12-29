from __future__ import annotations

import hashlib
import json
import os
import re
import resource
import signal
import stat
import subprocess
import sys
from contextlib import nullcontext, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic

if __name__ == "__main__":
    sys.path.append(str(Path.cwd()))

from scripts import decode_d18_pilot as pilot
from scripts import decode_d18b_reserve as reserve
from scripts import decode_d19_release as release
from scripts import decode_d19_synthetic as prior
from scripts import local_gpu
from scripts.decode_d18_launch import interrupt, locked, parse, save
from scripts.decode_d18_pilot_guard import require
from scripts.decode_d18_shadow_contract import fingerprint
from scripts.decode_d18b_shutdown import witness

ENTRY = Path("scripts/decode_d19_veto.py")
ROOT = prior.ROOT / "retention"
PLAN = ROOT / "registration.json"
CAPS = {"checks": 512, "identity": 400, "allocation": 512}
WALL = {"checks": 120, "identity": 120, "allocation": 180}
PREVIOUS = {"identity": "checks", "allocation": "identity"}
STUDY = "D19-allocator"
SUITES = {
    "tests.test_decode_d18b_reserve": 13,
    "tests.test_decode_d18b_reserved": 11,
    "tests.test_decode_d19_release": 16,
    "tests.test_decode_d19_veto": 15,
}


def path(stage, name):
    require(stage in CAPS and name in ("slot", "attempt", "result"), "path")
    return ROOT / f"{stage}.{name}.json"


def read(file, pin):
    require(fingerprint(pin), "digest")
    return parse(locked(file, pin))


def window(slot, stage):
    require(stage in CAPS and slot["id"] == STUDY and slot["stage"] == stage and slot["entry"] == str(ENTRY)
            and slot["explicit_go"] is True and slot["controllers_absent"] is True
            and slot["models"] is False and slot["remote_jobs"] is False
            and slot["allow_metal"] is (stage == "allocation")
            and type(slot["attempts"]) is int and slot["attempts"] == 1
            and type(slot["retries"]) is int and slot["retries"] == 0 and slot["stop_first"] is True
            and slot["guard"] == reserve.contract(CAPS[stage]), "permission")
    require(all(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", slot[k]) for k in ("start", "end")),
            "utc")
    begin, end = (datetime.fromisoformat(slot[k]) for k in ("start", "end"))
    require((end - begin).total_seconds() == WALL[stage], "duration")
    return begin, end


def counts(total):
    return dict(tests=total, failures=0, errors=0, skipped=0)


def controls(before):
    attempt = read(prior.ROOT / "synthetic.attempt.json", release.ORIGINAL_ATTEMPT)
    result = read(prior.ROOT / "synthetic.result.json", release.ORIGINAL_RESULT)
    require(result["passed"] is True and result["exit"] == 0 and "stop" not in result
            and result["data"] == counts(29) | {"catalog_opens": 0}
            and result["attempt_sha256"] == release.ORIGINAL_ATTEMPT
            and attempt["registration_sha256"] == release.ORIGINAL_SLOT
            and all(result[k] == value for k, value in attempt.items())
            and datetime.fromisoformat(result["end"]) <= before, "synthetic_evidence")
    prior.registered(attempt)
    guard = result["guard"]
    first = guard["preflight"]
    require(guard["pressure"] == 1 and guard["launches"] == 1 and guard["min_free_swap_mib"] >= 800
            and guard["growth_mib"] == 0 and guard["swapouts"] == guard["initial_swapouts"]
            and guard["stable_s"] >= 10 and 0 < guard["peak_bytes"] < 512 * 2**20
            and first["min_free_inactive_gib"] >= 7.45 and first["min_file_backed_gib"] >= 4
            and guard["min_free_inactive_gib"] >= 6.5 and guard["min_file_backed_gib"] >= 3.5
            and len(guard["departures"]) == 1 and guard["departures"][0]["empty"] == 2,
            "original_guard")
    proposal = read(release.PROPOSAL, release.PROPOSAL_SHA)
    require(proposal["retention"]["min_every_shape_bytes"] == release.GATE
            and proposal["retention"]["models"] == 0, "retention_proposal")
    return proposal["mlx_lm"]["sha256"]


def completed(stage, slot, attempt, result, pins, until):
    begin, end = window(slot, stage)
    require(result["passed"] is True and type(result["exit"]) is int and result["exit"] == 0
            and "stop" not in result and "failure" not in result and "checks_failed" not in result
            and result["model_authorized"] is False and result["rows"] == []
            and result["attempt_sha256"] == pins["attempt"] and attempt["slot_sha256"] == pins["slot"]
            and all(result[k] == value for k, value in attempt.items()) and attempt["stage"] == stage,
            "prior_result")
    require(begin <= datetime.fromisoformat(attempt["started"]) < datetime.fromisoformat(result["end"]) < end
            and datetime.fromisoformat(result["end"]) <= until, "prior_order")
    reserve.verify(result["guard"], CAPS[stage], launches=1)
    departure = result["guard"]["departures"][0]
    require(departure["prior"] == departure["late"] == [] and departure["polls"] == 2
            and result["operation"]["wall_s"] > 0 and result["operation"]["cpu_s"] > 0, "prior_shutdown")


def previous(stage, slot, plan, until):
    if stage not in PREVIOUS:
        require(slot["prior"] is None and slot["identity_sha256"] is None, "initial_stage")
        return None
    earlier = PREVIOUS[stage]
    pins = slot["prior"]
    require(set(pins) == {"slot", "attempt", "result"}, "earlier_pins")
    spec, attempt, result = (read(path(earlier, k), pins[k]) for k in ("slot", "attempt", "result"))
    require(slot["registration_sha256"] == spec["registration_sha256"], "different_protocol")
    completed(earlier, spec, attempt, result, pins, until)
    previous(earlier, spec, plan, datetime.fromisoformat(spec["start"]))
    if earlier == "checks":
        require(result["data"] == counts(sum(plan["suites"].values())) and slot["identity_sha256"] is None,
                "unverified_controls")
        return None
    identity = result["data"]
    require(slot["identity_sha256"] == result["identity_sha256"] == release.digest(identity)
            and slot["reviewed"] is True, "unreviewed_binary")
    return identity


def verify_plan(plan):
    sources = {name.replace(".", "/") + ".py" for name in SUITES}
    required = sources | {str(ENTRY), "scripts/decode_d19_release.py", "scripts/decode_d19_memory.py",
                          "scripts/decode_d18b_reserve.py", "scripts/decode_d18b_reserved.py",
                          "scripts/local_gpu.py", "experiments/decode/d18b/reserve/proposal.json"}
    require(plan["id"] == STUDY and plan["wall_s"] == WALL and plan["original_caps_mib"] == CAPS
            and plan["profile"] == reserve.PROFILE and plan["models"] is False and plan["suites"] == SUITES
            and plan["source_only_at_registration"] is True and required <= plan["files"].keys(),
            "registration")
    pilot.verify(plan["files"])


def registration(stage, slot_pin, started):
    slot = read(path(stage, "slot"), slot_pin)
    begin, end = window(slot, stage)
    require(begin <= started < end - timedelta(seconds=2), "outside_slot")
    plan = read(PLAN, slot["registration_sha256"])
    verify_plan(plan)
    reviewed = controls(begin)
    identity = previous(stage, slot, plan, begin)
    return plan, end, identity, reviewed


def availability(raw, status):
    lines = re.sub(r"\x1b\[[0-9;]*m", "", raw.decode(errors="replace"))
    require(status == 0 and raw and not re.search(
        r"(?i)\b(?:busy|unauthenticated|in[_ ]use|unavailable|not\s+free|unknown|error)\b", lines),
            "pool_status")
    require(all(re.search(rf"(?im)\b{account}\b[^\n]{{0,100}}\bfree\b", lines)
                for account in ("mac", "vm")), "pool_availability")
    return {"mac": "FREE", "vm": "FREE"}


def monitored_status(supervisor, record):
    start = monotonic()
    before = os.times()
    process = subprocess.Popen(
        ["colab-pool", "status"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, start_new_session=True,
    )
    journal = record["status_departure"] = {"root": process.pid}
    try:
        while True:
            supervisor.sample(process)
            remaining = 18 - (monotonic() - start)
            require(remaining > 0, "status_timeout")
            try:
                raw, _ = process.communicate(timeout=min(remaining, 0.04))
                break
            except subprocess.TimeoutExpired:
                continue
    finally:
        if process.poll() is None:
            with suppress(ProcessLookupError):
                if os.getpgid(process.pid) == process.pid:
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            process.wait(timeout=1)
        process.stdout.close()
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    reserve.shutdown.drain(process.pid, reserve.shutdown.Kernel(), [], lambda rss: supervisor.sample(peak=peak + rss),
                           journal)
    done = os.times()
    record["status_cpu_s"] = done.children_user + done.children_system - before.children_user - before.children_system
    record["status_wall_s"] = monotonic() - start
    require(record["status_wall_s"] <= 18, "status_timeout")
    return subprocess.CompletedProcess(process.args, process.returncode, raw)


def pool(supervisor, record):
    result = monitored_status(supervisor, record)
    record["status_sha256"] = hashlib.sha256(result.stdout).hexdigest()
    record["status_exit"] = result.returncode
    record["status_checked_at"] = datetime.now(UTC).isoformat()
    record["availability"] = availability(result.stdout, result.returncode)
    supervisor.admission()


def execute(stage, plan, identity, reviewed, emit):
    if stage == "checks":
        scope = pilot.Scope("synthetic")
        sys.addaudithook(scope)
        result = pilot.checks(plan, emit)
        require(scope.catalog_opens == 0 and not (release.FORBIDDEN | {"mlx", "numpy"}).intersection(sys.modules),
                "stdlib_only")
        return result
    release.install(reviewed, allow_core=stage == "allocation")
    if stage == "identity":
        return release.identity()
    require(stage == "allocation" and identity is not None, "allocation_scope")
    return release.allocate(identity, emit)


def child(stage, pin, fd, origin):
    require(int(origin) > 0 and stat.S_ISFIFO(os.fstat(fd).st_mode) and os.getpid() == os.getpgrp(), "channel")

    def emit(kind, values):
        data = memoryview((json.dumps([kind, values], separators=(",", ":"), allow_nan=False) + "\n").encode())
        while data:
            sent = os.write(fd, data)
            require(sent > 0, "pipe")
            data = data[sent:]

    try:
        record = read(path(stage, "attempt"), pin)
        require(record["stage"] == stage and record["supervisor"] == os.getppid()
                and not path(stage, "result").exists(), "parent")
        plan, end, identity, reviewed = registration(stage, record["slot_sha256"], datetime.now(UTC))
        data = execute(stage, plan, identity, reviewed, emit)
        require(datetime.now(UTC) < end and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss <
                reserve.contract(CAPS[stage])["combined_mib"] * 2**20, "worker_limit")
        output = {"data": data}
    except BaseException as error:
        output = {"failure": pilot.failure(error)}
    try:
        emit("complete", output | {"departure": witness()})
    finally:
        os.close(fd)
    return 0


def accept(record, kind, values):
    if kind == "row":
        require(record["stage"] == "allocation" and len(record["rows"]) < 12, "extra_row")
        record["rows"].append(values)
    elif kind == "checks_failed":
        require(record["stage"] == "checks" and kind not in record, "checks_report")
        record[kind] = values
    else:
        require(kind == "complete" and set(values) in ({"data"}, {"failure"}), "unexpected_message")
        record.update(values)


def conclude(record, plan):
    stage = record["stage"]
    require("failure" not in record and "checks_failed" not in record and "data" in record, "worker_failure")
    if stage == "checks":
        require(record["data"] == counts(sum(plan["suites"].values())), "checks")
    elif stage == "identity":
        record["identity_sha256"] = release.digest(record["data"])
    else:
        require(record["data"] == release.verdict(record["rows"]), "decision")
    reserve.verify(record["guard"], CAPS[stage], launches=1)
    departure = record["guard"]["departures"][0]
    require(departure["prior"] == departure["late"] == [] and departure["polls"] == 2, "descendant")


def run(stage, pin):
    started = datetime.now(UTC)
    require(stage in CAPS and fingerprint(pin) and not path(stage, "result").exists(), "invocation")
    record = dict(stage=stage, slot_sha256=pin, supervisor=os.getpid(), started=started.isoformat())
    record["attempt_sha256"] = save(path(stage, "attempt"), record)
    record.update(passed=False, exit=75, step="registration", rows=[], model_authorized=False,
                  allocation_qualified=None)
    try:
        plan, end, _, _ = registration(stage, pin, started)
        record["step"] = "admission"
        supervisor = reserve.Supervisor(end, CAPS[stage], reserve.original())
        record["guard"] = supervisor.guard
        supervisor.preflight()
        lock = nullcontext()
        if stage == "allocation":
            record["step"] = "status"
            pool(supervisor, record)
            record["step"] = "lock"
            lock = local_gpu.acquire_gpu("D19 synthetic tail retention")
        with lock:
            record["step"] = "worker"
            record["operation"] = supervisor.launch(
                [str(ENTRY), "--worker", stage, record["attempt_sha256"]],
                lambda kind, values: accept(record, kind, values),
            )
            supervisor.sample(active=True)
            conclude(record, plan)
            require(datetime.now(UTC) < end, "deadline")
        record.update(passed=True, exit=0)
        if stage == "allocation":
            record["allocation_qualified"] = record["data"]["decision"] == "funded_prefill_only"
    except BaseException as error:
        record["stop"] = pilot.failure(error)
    record["end"] = datetime.now(UTC).isoformat()
    record["result_sha256"] = save(path(stage, "result"), record)
    print(json.dumps({k: v for k, v in record.items() if k not in ("data", "rows")} |
                     {"summary": record.get("data") if stage != "identity" else None}))
    return record["exit"]


def main():
    require(sys.platform == "darwin" and sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
            and Path(__file__).absolute() == ENTRY.absolute() and os.getpriority(os.PRIO_PROCESS, 0) == 19
            and not any(k.startswith("DYLD_") and v for k, v in os.environ.items()), "process")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    signal.signal(signal.SIGTERM, interrupt)
    option, stage, pin, *extra = sys.argv[1:]
    require(stage in CAPS and fingerprint(pin), "stage")
    if option == "--worker":
        require(len(extra) == 2, "worker_arguments")
        return child(stage, pin, int(extra[0]), extra[1])
    require(option == "--go" and not extra, "arguments")
    return run(stage, pin)


if __name__ == "__main__":
    raise SystemExit(main())
