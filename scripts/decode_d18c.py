from __future__ import annotations

import json
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

if __name__ == "__main__":
    sys.path.append(str(Path.cwd()))

from scripts import decode_d18_compare as compare
from scripts import decode_d18_pilot as pilot
from scripts import decode_d18b_status as status
from scripts import decode_d18c_guard as guard
from scripts import decode_resource as resource
from scripts.decode_d18_launch import save
from scripts.decode_d18_pilot_guard import require
from scripts.decode_d18_shadow_contract import digest, fingerprint

ENTRY = Path("scripts/decode_d18c.py")
SLOT = resource.ROOT / "proof.slot.json"
ATTEMPT = resource.ROOT / "proof.attempt.json"
GRANT = resource.ROOT / "proof.grant.json"
WORKERS = resource.ROOT / "proof.workers.json"
RESULT = resource.ROOT / "proof.result.json"
PREVIOUS = "d9624bd3395328316cb4a29ec6136c6ebbb2a5c3c08f009a6f1b1d6d232e2ac2"
SEAL = "313779aa658f337396ab0a82fa08848203e01d641470287090e3ac6b9e5cc485"
ORDERED = "a12be663771c0213cb38d58b1d3e097e18fea11d88cbd8eae2110e7d361189be"
ORDER = [["A", "stock"], ["A", "tap"]]
WALL = 240
EXPOSURE = pilot.ROOT / "pilot.measurement.result.json"


def schedule(pin, now):
    slot = status.read(SLOT, pin)
    require(slot["id"] == "D18c-resource" and slot["entry"] == str(ENTRY)
            and slot["explicit_go"] is slot["controllers_absent"] is slot["cpu_only"] is slot["stop_first"] is True
            and slot["score"] is slot["remote_jobs"] is slot["promotion"] is False
            and status.bridge.counter(slot["attempts"], 1) and status.bridge.counter(slot["retries"], 0)
            and slot["order"] == ORDER and slot["guard"] == guard.LIMITS, "permission")
    begin = datetime.fromisoformat(slot["start"])
    end = begin + timedelta(seconds=WALL)
    require(status.stamp(begin) == slot["start"] and status.stamp(end) == slot["deadline"]
            and begin <= now < end - timedelta(seconds=2), "outside_slot")
    plan, earlier = resource.reviewed(slot, begin)
    require(plan["d18c"] == {
        "entry": str(ENTRY), "order": ORDER, "wall_s": WALL, "guard": guard.LIMITS,
        "exposure_sha256": PREVIOUS, "pcm_sha256": SEAL, "ordered_ids_sha256": ORDERED,
        "windows_per_arm": 12, "packets_per_arm": 1410, "min_tap_dispatches": 1, "score": False, "reuse": False,
    }, "proof_plan")
    prior, extension, _ = status.workload(earlier, begin)
    exposure = status.read(EXPOSURE, PREVIOUS)
    require(exposure["grant_sha256"] == plan["original_grant_sha256"]
            == extension["files"][str(status.bridge.continuation.EARLIER)]
            and prior["order"][:2] == ORDER and prior["development"] is True
            and exposure["guard"]["launches"] == len(exposure["operations"]) == 1
            and exposure["operations"][0]["received"] == exposure["operations"][0]["result"]["windows"] == 12
            and exposure["stop"]["reason"] == "descendant" and exposure["valid_windows"] == 0
            and exposure["passed"] is False, "prior_exposure")
    return slot, end, earlier, prior


def registered(record):
    bundle = status.bridge.continuation.original_registered(record)
    _, study, _, prepared, grant = bundle
    slot, end, _, prior = schedule(grant["slot_sha256"], datetime.now(UTC))
    attempt = status.read(ATTEMPT, grant["proof_attempt_sha256"])
    require(grant["id"] == "D18c-unscored" and all(grant[k] == value for k, value in attempt.items())
            and grant["scored"] is grant["promotion"] is False
            and grant["valid_windows"] == grant["reusable_pairs"] == 0
            and all(grant[k] == slot[k] for k in ("resource_checks", "resource_plan_sha256"))
            and grant["supervisor"] == attempt["supervisor"] == record["supervisor"]
            and grant["release"] == slot["start"] and grant["deadline"] == slot["deadline"]
            and all(grant[k] == prior[k] for k in ("registration_sha256", "prior_sha256", "files"))
            and datetime.fromisoformat(attempt["start"]) <= datetime.fromisoformat(grant["status_checked_at"])
            <= datetime.fromisoformat(record["start"]) < end, "proof_grant")
    guard.verify(grant["setup_guard"], "setup")
    resource.pool.verify(grant)
    require(study["pacing"]["fresh_process_order"][:2] == ORDER and study["panel"]["development"] is True
            and study["panel"]["blocks"]["A"]["ordered_ids_sha256"] == ORDERED
            and prepared["blocks"]["A"] == SEAL, "proof_block")
    return *bundle[:-1], prior


def worker_path(stage, name):
    if stage != "measurement":
        return pilot.ROOT / f"pilot.{stage}.{name}.json"
    require(name in ("attempt", "result"), "path")
    return WORKERS if name == "attempt" else RESULT


def worker(args):
    require(len(args) == 5 and args[0] == "measurement" and args[2] in ("0", "1"), "worker_scope")
    pilot.GRANT = GRANT
    pilot.registered = registered
    pilot.path = worker_path
    pilot.exclude_training_frontend = status.bridge.continuation.frontend
    pilot.verify_runtime = status.bridge.continuation.runtime
    return pilot.child(*args)


class Replay:
    def __init__(self):
        self.reference = []
        self.ids = []
        self.dispatched = False
        self.warmup = self.runtime = None

    def receive(self, operation, kind, data):
        require("peak_bytes" not in operation, "after_complete")
        if kind == "failure":
            operation["failure"] = {key: data[key] for key in ("type", "module", "line", "reason") if key in data}
            require(False, "worker_failure")
        if kind == "startup":
            require(not operation.get("ready") and fingerprint(data["warmup_proof"])
                    and self.warmup in (None, data["warmup_proof"]), "startup")
            self.warmup = data["warmup_proof"]
            operation["ready"] = True
            return
        require(operation.get("ready") is True, "missing_startup")
        position = operation["received"]
        if kind == "complete":
            require(position == data["windows"] == 12 and operation["packets"] == 1410
                    and data["catalog_opens"] == 1 and fingerprint(data["runtime"])
                    and self.runtime in (None, data["runtime"]) and 0 < data["peak"] < 2560 * 2**20, "totals")
            require(digest(self.ids) == ORDERED, "input_order")
            self.runtime = data["runtime"]
            operation.update(peak_bytes=data["peak"], threads_after=data["threads_after"])
            return
        require(kind == "window" and data["block"] == "A" and position < 12, "window")
        tap = operation["arm"] == "tap"
        compare.validate(data, tap)
        proof = digest([[data[k] for k in compare.WINDOW], [[t[k] for k in compare.PARITY] for t in data["turns"]]])
        if tap:
            require(len(self.reference) == 12 and self.reference[position] == proof, "parity")
            self.dispatched |= any(t["submitted"] for t in data["turns"])
        else:
            require(position == len(self.reference), "duplicate")
            self.reference.append(proof)
            self.ids.append(data["id"])
        operation["received"] += 1
        operation["packets"] += data["packets"]

    def run(self, record, end, spec):
        previous = record["setup_guard"]
        for index, (_, arm) in enumerate(ORDER):
            record["step"] = arm + "_admission"
            supervisor = guard.Supervisor(end, arm, previous)
            operation = dict(arm=arm, received=0, packets=0, guard=supervisor.guard)
            record["operations"].append(operation)
            supervisor.preflight()
            operation["helpers"] = status.helpers(spec)
            record["step"] = arm + "_worker"
            usage = supervisor.launch(
                [str(ENTRY), "--worker", "measurement", record["workers_sha256"], str(index)],
                lambda kind, data: self.receive(operation, kind, data),
            )
            supervisor.admission()
            supervisor.sample(active=True)
            guard.verify(supervisor.guard, arm)
            require("peak_bytes" in operation and usage["cpu_s"] > 0 and usage["wall_s"] > 0, "worker_totals")
            previous = supervisor.guard
        require(self.dispatched, "tap_unexercised")


def setup(record, end, spec, prior):
    record["step"] = "setup_admission"
    supervisor = guard.Supervisor(end, "setup")
    record["setup_guard"] = supervisor.guard
    supervisor.preflight()
    record["initial_helpers"] = status.helpers(spec)
    supervisor.sample()
    record["step"] = "status"
    resource.checked_status(supervisor, record, lambda row: guard.verify(row, "setup"))
    record["setup_guard"] = supervisor.guard
    record["final_helpers"] = status.helpers(spec)
    supervisor.sample()
    guard.verify(supervisor.guard, "setup")
    record["step"] = "grant"
    grant = record | {k: prior[k] for k in ("registration_sha256", "prior_sha256", "files")}
    record["grant_sha256"] = save(GRANT, grant)
    worker_record = {k: grant[k] for k in ("registration_sha256", "prior_sha256", "release", "supervisor")}
    worker_record.update(stage="measurement", start=datetime.now(UTC).isoformat(), grant_sha256=record["grant_sha256"])
    record["workers_sha256"] = save(WORKERS, worker_record)


def run(pin):
    require(fingerprint(pin) and not any(p.exists() for p in (ATTEMPT, GRANT, WORKERS, RESULT)), "spent")
    start = datetime.now(UTC)
    record = dict(id="D18c-unscored", slot_sha256=pin, supervisor=os.getpid(), start=start.isoformat(),
                  cpu_only=True, valid_windows=0, reusable_pairs=0, promotion=False, scored=False)
    record["proof_attempt_sha256"] = save(ATTEMPT, record)
    record.update(step="registration", operations=[])
    try:
        slot, end, spec, prior = schedule(pin, start)
        record.update(release=slot["start"], deadline=slot["deadline"], resource_checks=slot["resource_checks"],
                      resource_plan_sha256=slot["resource_plan_sha256"])
        setup(record, end, spec, prior)
        Replay().run(record, end, spec)
        require(datetime.now(UTC) < end, "deadline")
        record.update(passed=True, exit=0, disposition="resource_only")
    except BaseException as error:
        launched = sum(op["guard"]["launches"] for op in record["operations"])
        reason = pilot.failure(error)
        disposition = "interrupted_unscored" if launched else "refused_before_worker"
        if reason.get("reason") == "tap_unexercised":
            disposition = "unexercised_tap"
        record.update(passed=False, exit=75, stop=reason, disposition=disposition)
    record["end"] = datetime.now(UTC).isoformat()
    sealed = save(RESULT, record)
    print(json.dumps({k: record[k] for k in ("exit", "step", "disposition")} | {"result_sha256": sealed}))
    return record["exit"]


def main():
    resource.initialize(__file__, ENTRY)
    option, *args = sys.argv[1:]
    if option == "--worker":
        return worker(args)
    require(option == "--go-proof" and len(args) == 1, "proof_arguments")
    return run(args[0])


if __name__ == "__main__":
    raise SystemExit(main())
