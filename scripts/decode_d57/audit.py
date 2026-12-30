from __future__ import annotations

from scripts.decode_d51 import LIB, MOONSHINE
from scripts.reasoning_audio_repair.common import encoded

from . import CAPACITIES, OUTPUT, PROTOCOL_SHA, RESULT, d51, digest, protocol, raw, read, require, save, sha
from .replay import replay
from .score import compare


def runtime(data):
    api = read(MOONSHINE)["api"]
    require(data["binary"] == dict(library=api[LIB], ort=api["moonshine_voice/" + d51()["native"]["ort"]]),
            "stock Moonshine")
    require(data["plan_sha256"] == protocol()["prior"]["experiments/decode/d48/plan.json"], "paced authority")


def costs(record, proof):
    data = record["data"]
    return dict(worker_wall_ns=record["wall_ns"], process_cpu_ns=record["process_cpu_ns"],
                children_cpu_ns=record["children_cpu_ns"], rss_bytes=record["peak_rss_bytes"],
                child_rss_bytes=record["peak_child_rss_bytes"], peak_physical_bytes=record["peak_physical_bytes"],
                group_rss_bytes=proof["rss"], group_physical_bytes=proof["physical"],
                group_combined_bytes=proof["combined"], group_samples=proof["samples"], group_empty=proof["empty_group"],
                group_wall_ns=round(proof["elapsed"] * 10**9), grant_to_worker_ns=record["grant_to_worker_ns"],
                preflight_ns=proof["preflight_ns"], setup_wall_ns=data["setup_wall_ns"],
                setup_cpu_ns=data["setup_cpu_ns"], listener_setup_ns=data["listener_setup_ns"],
                language_setup_ns=data["decode"]["language_setup_ns"], voice_warm_ns=data["voice_warm_ns"],
                input_read_ns=data["input_read_ns"], resident_wall_ns=data["ended"] - data["admitted"],
                resident_cpu_ns=data["cpu"], released_leases=data["released_leases"])


def result(history, plan):
    source = protocol()["input"]["source"]
    summary = dict(study="D57", plan_sha256=plan, protocol_sha256=PROTOCOL_SHA,
                   development=True, exposed=True, exposure=source["exposure"], attribution=source["attribution"],
                   license=source["license"], source=source["license_url"], production_edit=False,
                   playback=False, live_microphone=False, simulated=False, pooling=False,
                   synthetic_tests=history["synthetic"][0]["tests"], qualifying_arm="primary",
                   origin="scheduled_sample_arrival", tail_origin="scheduled_final_sample",
                   deadline="strictly_after_actual_next_scheduled_arrival",
                   first_audio="first_authorized_nonzero_queue_release", stall="projected")
    assignment = None
    for stage in CAPACITIES:
        record, proof = history[stage]
        data = record["data"]
        runtime(data)
        if assignment is None:
            assignment = data["inputs"]
        require(data["inputs"] == assignment, "changed inputs")
        root = OUTPUT / stage
        require(not (root / "unfinished.json").exists(), "unfinished turn")
        turns = replay(data, stage, root, plan)
        report = compare(turns, stage)
        summary[stage] = report | dict(costs=costs(record, proof), receipt_sha256=proof["receipt"],
                                       guard_sha256=digest(root / "guard.json"), journal_sha256=data["head"])
    return summary


def collect(history, report):
    summary = result(history, report["plan_sha256"])
    payload = encoded(summary) + b"\n"
    if report["phase"] == "export":
        require(save(RESULT, summary) == sha(payload), "export")
    else:
        require(report["phase"] == "verify" and history["export"][0]["result_sha256"] == sha(payload),
                "verification")
    require(raw(RESULT) == payload, "aggregate replay")
    report.update(result_sha256=sha(payload), decision=summary["primary"]["decision"]["outcome"])
