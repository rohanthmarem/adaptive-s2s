from __future__ import annotations

import hashlib
import json
import os
import resource
import signal
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

if __name__ == "__main__":
    sys.path.append(str(Path.cwd()))

from scripts import decode_d18b_pool as pool
from scripts import decode_d18b_reserved as base
from scripts.decode_d18_launch import interrupt, save
from scripts.decode_d18_pilot_guard import require

pilot = base.pilot
bridge = base.bound.bridge
reserve = base.reserve
read = base.checks.read
ENTRY = Path("scripts/decode_d18b_status.py")
ROOT = base.ROOT / "status"
PLAN = ROOT / "registration.json"
SLOT = ROOT / "pilot.synthetic.slot.json"
SCHEDULE = ROOT / "pilot.setup.schedule.json"
GRANT = ROOT / "pilot.measurement.slot.json"
REFUSAL = ROOT / "pilot.setup.refused.json"
EARLIER_SHA = "597b824012a97bddd419c63c5aef6e83e29761aa35439a6c568e4636b255fe86"
FAILURE_SHA = "589f20b7d934260e50e4c04bec8327247fb58366bf051b93e2629a75c2abde56"
SUITES = {"tests.test_decode_d18b_pool": 27, "tests.test_decode_d18b_status": 10}


def output(current, stage, name):
    require(current in ("synthetic", "measurement") and stage in pilot.WALL
            and name in ("attempt", "result"), "path")
    return (ROOT if stage == current else pilot.ROOT) / f"pilot.{stage}.{name}.json"


def protocol(pin):
    plan = read(PLAN, pin)
    dependencies = {str(ENTRY), "scripts/decode_d18b_pool.py", str(base.ENTRY)}
    dependencies.update(name.replace(".", "/") + ".py" for name in SUITES)
    require(plan["id"] == "D18b-status" and plan["entry"] == str(ENTRY) and plan["suites"] == SUITES
            and plan["command"] == list(pool.COMMAND) and plan["cli_sha256"] == pool.CLI_SHA
            and plan["status_timeout_s"] == pool.LIMIT and plan["period_s"] == pool.PERIOD
            and plan["measurement_changed"] is plan["promotion"] is False
            and dependencies <= plan["files"].keys(), "protocol")
    pilot.verify(plan["files"])
    earlier = read(base.ROOT / SCHEDULE.name, EARLIER_SHA)
    failure = read(base.ROOT / REFUSAL.name, FAILURE_SHA)
    require(failure["reserve_schedule_sha256"] == EARLIER_SHA and failure["step"] == "status"
            and failure["exit"] == 75 and failure["passed"] is False and failure["measurement_launches"] == 0
            and failure["stop"] == {"module": "decode_d18_supervision.py", "line": 53, "type": "OSError"}
            and failure["receipts_checked"] == [95, 28, 10, 55], "refusal")
    base.scheduled(earlier)
    return plan, earlier, datetime.fromisoformat(failure["end"])


def synthetic(slot):
    require(slot["entry"] == str(ENTRY) and slot["suites"] == SUITES and slot["stage"] == "synthetic"
            and slot["explicit_go"] is slot["controllers_absent"] is slot["stop_first"] is True
            and slot["model"] is slot["status_command"] is slot["setup"] is slot["measurement"] is False
            and bridge.counter(slot["attempts"], 1) and bridge.counter(slot["retries"], 0)
            and slot["limits"] == reserve.contract(512), "checks_scope")
    start = datetime.fromisoformat(slot["start"])
    require(datetime.fromisoformat(slot["deadline"]) == pilot.slot(slot["start"], "synthetic", start),
            "checks_window")
    return start


def verify_receipt(slot, attempt, result, pins, before):
    start = synthetic(slot)
    finished = datetime.fromisoformat(result["end"])
    require(start <= datetime.fromisoformat(attempt["start"]) < finished < datetime.fromisoformat(slot["deadline"])
            and finished <= before and attempt["stage"] == "synthetic" and attempt["release"] == slot["start"]
            and attempt["registration_sha256"] == pins["slot"] and result["attempt_sha256"] == pins["attempt"]
            and attempt["grant_sha256"] is attempt["prior_sha256"] is None
            and all(result[k] == v for k, v in attempt.items()), "checks_link")
    require(result["passed"] is True and bridge.counter(result["exit"], 0) and result["step"] == "payload"
            and not {"checks_failed", "failure", "stop"}.intersection(result)
            and result["data"] == base.checks.counts(sum(SUITES.values())) | {"catalog_opens": 0}
            and len(result["operations"]) == 1 and result["operations"][0]["received"] == 0
            and all(result["operations"][0][k] > 0 for k in ("cpu_s", "wall_s")), "checks_result")
    reserve.verify(result["guard"], 512, launches=1)
    departure = result["guard"]["departures"][0]
    require(departure["prior"] == departure["late"] == [] and departure["polls"] == 2, "checks_departure")


def timing(spec, earlier):
    first, latest = base.design(spec)
    changing = {"id", "setup", "measurement_latest", "latest_deadline", "host_reserved_until", "account_status"}
    require(all(spec[k] == v for k, v in earlier.items() if k not in changing)
            and spec["status_entry"] == str(ENTRY) and spec["status_refusal_sha256"] == FAILURE_SHA
            and spec["account_status"] == "synchronous_group_observer" and spec["status_go"] is True
            and spec["status_result_root"] == str(ROOT) and spec["measurement_go"] is True
            and datetime.fromisoformat(spec["latest_deadline"]) == latest + timedelta(seconds=480),
            "status_schedule")
    return first, latest


def schedule(pin):
    spec = read(SCHEDULE, pin)
    plan, earlier, refused = protocol(spec["status_plan_sha256"])
    first, latest = timing(spec, earlier)
    pins = spec["status_checks"]
    require(set(pins) == {"slot", "attempt", "result"}, "status_pins")
    slot, attempt, result = bridge.documents(ROOT, pins)
    require(slot["status_plan_sha256"] == spec["status_plan_sha256"]
            and refused <= datetime.fromisoformat(slot["start"]), "status_order")
    verify_receipt(slot, attempt, result, pins, first)
    return spec, first, latest


def registered(record):
    stage = record["stage"]
    if stage == "synthetic":
        slot = read(SLOT, record["registration_sha256"])
        plan, _, refused = protocol(slot["status_plan_sha256"])
        start = synthetic(slot)
        require(start >= refused and record["release"] == slot["start"]
                and record["prior_sha256"] is record["grant_sha256"] is None, "checks_grant")
        return slot, plan, None, None, None
    require(stage == "measurement", "stage")
    bundle = base.bound.registered(record)
    grant = bundle[-1]
    spec, _, _ = schedule(grant["reserve_schedule_sha256"])
    require(all(grant[k] == spec[k] for k in ("status_plan_sha256", "status_refusal_sha256", "status_checks",
                                             "status_entry", "status_go", "measurement_go")), "grant_pin")
    pool.verify(grant)
    base.bind(spec, grant, datetime.fromisoformat(record["start"]))
    return bundle


class Controls(base.checks.prior.Synthetic):
    def run(self, supervisor, stage):
        data = super().run(supervisor, stage)
        reserve.verify(supervisor.guard, 512, launches=1)
        departure = supervisor.guard["departures"][0]
        require(departure["prior"] == departure["late"] == [] and departure["polls"] == 2, "descendant")
        return data


def workload(spec, before):
    plan = read(base.bound.PLAN, spec["binding_sha256"])
    original = base.bound.validate(plan, spec)
    initial = bridge.documents(bridge.isolated.ROOT, bridge.ISOLATED)
    extension = bridge.verify_sources(original, initial[0])
    bridge.evidence(*initial, extension["suites"], bridge.ISOLATED, before)
    base.bound.at_success(bridge.bridge_proof, spec, original, before)
    pins = {k: spec["binding_" + k + "_sha256"] for k in bridge.ISOLATED}
    proof = bridge.documents(base.bound.OUTPUT, pins)
    base.bound.check_evidence(*proof, plan, spec | {"status_checked_at": before.isoformat()}, pins)
    earlier = bridge.continuation.EARLIER
    prior = read(earlier, extension["files"][str(earlier)])
    pilot.verify(prior["files"])
    return prior, extension, datetime.fromisoformat(proof[-1]["end"])


def helpers(spec):
    rule = spec["setup_idle_helpers"]
    rows = reserve.processes()
    result = {}
    for pid, parent, group in rule["pid_ppid_pgid"]:
        if pid not in rows:
            continue
        actual, pgid, state, cpu, rss, command = rows[pid]
        raw = command.encode()
        require((actual, pgid) == (parent, group) and len(raw) == rule["bytes"]
                and hashlib.sha256(raw).hexdigest() == rule["sha256"], "helper_identity")
        require(cpu == rule["cpu_pct"] and state[0] in rule["states"]
                and 0 < rss < rule["max_rss_kib_exclusive"], "helper_activity")
        result[str(pid)] = rss
    return result


def stamp(when):
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


def issue(spec, receipt, previous, extension, checked, now):
    start = now.replace(microsecond=0) + timedelta(seconds=8)
    grant = {k: previous[k] for k in extension["unchanged_grant_fields"]} | spec | receipt
    grant.update(id="D18b-status-measurement", registered_at=now.isoformat(), files=previous["files"],
                 release=stamp(start), deadline=stamp(start + timedelta(seconds=480)), step="grant")
    bridge.measurement(grant, extension, start)
    bridge.setup(grant, checked, start)
    pool.verify(grant)
    base.bind(spec, grant, start)
    return grant


def setup(pin):
    require(not any(p.exists() for p in (GRANT, REFUSAL, output("measurement", "measurement", "attempt"),
                                        output("measurement", "measurement", "result"))), "spent")
    before = datetime.now(UTC)
    receipt = dict(reserve_schedule_sha256=pin, started=before.isoformat(), step="registration",
                   prior_pairs_reused=0, measurement_launches=0, remote_launches=0)
    try:
        spec, first, latest = schedule(pin)
        require(first <= before < latest, "outside_setup")
        prior, extension, checked = workload(spec, before)
        receipt.update(receipts_checked=[95, 28, 10, 55, sum(SUITES.values())], step="admission")
        supervisor = reserve.Supervisor(latest, 400, reserve.original())
        receipt["setup_guard"] = supervisor.guard
        receipt["setup_checked_at"] = datetime.now(UTC).isoformat()
        supervisor.preflight()
        receipt["initial_helper_rss_kib"] = helpers(spec)
        supervisor.sample()
        receipt["step"] = "status"
        pool.check(supervisor, receipt)
        receipt["final_helper_rss_kib"] = helpers(spec)
        supervisor.sample()
        receipt["step"] = "binding"
        grant = issue(spec, receipt, prior, extension, checked, datetime.now(UTC))
        supervisor.sample()
        require(datetime.now(UTC) < datetime.fromisoformat(grant["release"]), "grant_late")
        grant_sha = save(GRANT, grant)
    except BaseException as error:
        receipt.update(passed=False, exit=75, stop=pilot.failure(error), end=datetime.now(UTC).isoformat())
        sha = save(REFUSAL, receipt)
        print(json.dumps(receipt | {"refusal_sha256": sha}))
        return 75
    print(json.dumps(receipt | {"grant_sha256": grant_sha, "release": grant["release"], "deadline": grant["deadline"]}))
    return 0


def main():
    require(sys.platform == "darwin" and sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
            and Path(__file__).absolute() == ENTRY.absolute() and os.getpriority(os.PRIO_PROCESS, 0) == 19
            and not any(k.startswith("DYLD_") and v for k, v in os.environ.items()), "process")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    signal.signal(signal.SIGTERM, interrupt)
    option, *args = sys.argv[1:]
    if option == "--go-setup":
        require(len(args) == 1 and base.checks.fingerprint(args[0]), "setup_arguments")
        return setup(args[0])
    worker = option == "--worker"
    stage = args[0] if worker else option.removeprefix("--go-")
    require(stage in ("synthetic", "measurement"), "stage")
    synthetic_only = stage == "synthetic"
    indices = ("0",) if synthetic_only else ("0", "1", "2", "3")
    require((worker and len(args) == 5 and args[2] in indices)
            or (option == "--go-" + stage and len(args) == (2 if synthetic_only else 4)), "arguments")
    pilot.LAUNCHER = ENTRY
    pilot.REGISTRATION = SLOT if synthetic_only else bridge.continuation.ORIGINAL
    pilot.GRANT = GRANT
    pilot.Supervisor = reserve.Supervisor
    pilot.Study = Controls if synthetic_only else base.Replay
    pilot.registered = registered
    pilot.path = lambda current, name: output(stage, current, name)
    if worker:
        if synthetic_only:
            pilot.checks = bridge.continuation.observed(base.checks.prior.checks)
        else:
            pilot.exclude_training_frontend = bridge.continuation.frontend
            pilot.verify_runtime = bridge.continuation.runtime
        return pilot.child(*args)
    return pilot.run(stage, *args)


if __name__ == "__main__":
    raise SystemExit(main())
