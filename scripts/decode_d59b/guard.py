from __future__ import annotations

import os

from scripts.decode_d59.guard import admitted, validate
from scripts.reasoning_audio_repair.common import encoded, require, sha

from .contract import HELD, OUTPUT, PLAN, PROTOCOL_SHA, PUBLIC, RESULT, STAGES, protocol, raw, read


def envelope(engine):
    require(engine["study"] == "D59", "engine")
    return dict(study="D59B", d59_hold_sha256=HELD, engine=engine)


def packet(path):
    payload = raw(path)
    engine = read(path)["engine"]
    require(payload == encoded(envelope(engine)) + b"\n", "unbound_packet")
    return engine, sha(payload)


def precondition(before, cap, current, swap):
    require(admitted(before, True, cap, before["initial"], before["swap_initial"])
            and admitted(before, True, cap, current, swap), "pre_stage_floor")


def verify(stage, plan, previous, launch, proof, record, admission, receipt):
    require(encoded(launch["before"]) == encoded(proof["before"]), "pre_stage_changed")
    precondition(proof["before"], proof["limit"], proof["initial"], proof["swap_initial"])
    validate(launch, proof, stage, plan, previous)
    require(proof["receipt"] == receipt and record["phase"] == stage and record["admission"] == admission
            and record["status"] == "matched" and record["plan_sha256"] == plan
            and record["protocol_sha256"] == PROTOCOL_SHA and "error" not in record
            and "failure_lines" not in record, "worker_identity")
    require(all(type(record[k]) is int and record[k] >= 0 for k in (
        "grant_to_worker_ns", "wall_ns", "process_cpu_ns", "children_cpu_ns", "peak_rss_bytes", "peak_child_rss_bytes"))
        and 0 < record["wall_ns"] <= round(proof["elapsed"] * 1e9)
        and 0 < record["peak_rss_bytes"] + record["peak_child_rss_bytes"] <= proof["limit"] * 2**20,
        "worker_limits")
    if stage == "synthetic":
        plan_data = read(PLAN)
        require(record["tests"] == record["planned"] == plan_data["tests"] and record["inference"] is False
                and record["frozen_tests"] == 45 and record["additional_tests"] == plan_data["additional_tests"]
                and record["failed"] == [], "synthetic_count")
    if stage == "screen":
        require(record["decision"] in ("eligible", "bound_veto", "audio_veto", "ineligible")
                and record["pace_allowed"] is (record["decision"] == "eligible"), "screen_decision")
    if stage in ("export", "verify"):
        require(record["result_sha256"] == sha(raw(PUBLIC)) and record["engine_sha256"] == sha(raw(RESULT)),
                "export_changed")


def preceding(stage, plan):
    previous, history = None, {}
    for name in STAGES[:STAGES.index(stage)]:
        if name == "pace" and not history["screen"][0]["pace_allowed"]:
            require(not os.path.lexists(OUTPUT / name), "timed_after_veto")
            continue
        root = OUTPUT / name
        launch, admission = packet(root / "admission.json")
        proof, digest = packet(root / "guard.json")
        record, receipt = packet(root / "receipt.json")
        verify(name, plan, previous, launch, proof, record, admission, receipt)
        history[name], previous = (record, proof), digest
    if stage == "pace":
        require(history["screen"][0]["pace_allowed"], "screen_veto")
    return previous, history


def claim(output, public, stage, history, before):
    cap = protocol()["limits"][stage][0]
    precondition(before, cap, before["initial"], before["swap_initial"])
    require(output.resolve() == output and os.path.lexists(public) == (stage == "verify"), "output_collision")
    if stage == "synthetic":
        output.mkdir(parents=True, mode=0o700, exist_ok=False)
    root = output / stage
    require(set(output.iterdir()) == {output / name for name in history} and root.resolve() == root, "stage_collision")
    root.mkdir(mode=0o700, exist_ok=False)
    return root
