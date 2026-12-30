from __future__ import annotations

import argparse
import os
from pathlib import Path
from statistics import median

from scripts import decode_d48_results as prior
from scripts import decode_d49_seal as seal
from scripts.decode_d45_results import difference, match, parse, preview, read
from scripts.reasoning_audio_repair.common import ROOT, encoded, require, sha, write_once


RESULT = seal.PLAN.with_name("result.json")
VARIANTS = ("control", "tiles")
PAIRS = ((1, 2), (4, 3), (6, 5), (7, 8))
ORDER = tuple(VARIANTS[i] for i in (0, 0, 1, 1, 0, 1, 0, 0, 1))
OP_PAIRS = 48
COSTS = ("cycle_cpu", "cycle_wall", "turn_cpu", "turn_wall", "request_cpu", "request_wall",
         "voice_warm", "voice_cpu", "voice_disposal", "create", "tts_cpu", "helper_cpu",
         "tts_caller_plus_helper_cpu", "operator_wall", "first_create", "first_helper_cpu")


def speech(trace, row, contract):
    tiled = trace["variant"] == "tiles"
    match(trace, disposed=True, library_sha256=contract.candidate if tiled else seal.CONTROL_SHA)
    pairs = OP_PAIRS if tiled else 0
    warm = seal.operations(trace["warm_ops"], pairs)
    require(warm["ns"]["operator_wall"] <= trace["voice_warm_ns"], "warm_overlap")
    delivery, jobs = trace["delivery"], trace["jobs"]
    match(delivery, status="accepted", terminal="stop", offer_after=contract.control["offer_after"])
    work, releases = delivery["work"], delivery["audio"]["release_ns"]
    decision = delivery["decision_ns"]
    require(len(work) == len(jobs) == len(releases) == len(contract.segments), "voice_count")
    per_job = []
    for index, (job, item, release, segment) in enumerate(zip(jobs, work, releases, contract.segments, strict=True)):
        match(item, preview=index == 0, released=True, creates=1, generated_frames=segment["frames"], discard_ns=None)
        match(job, preview=index == 0, finished=True, aborted=False, frames=segment["frames"], calls=1,
              thread_cpu_ns=item["thread_cpu_ns"], wall_ns=item["wall_ns"])
        require(max(decision, item["end_ns"]) <= release <= delivery["wall_ns"]
                and (index == 0 or releases[index - 1] <= item["issued_ns"]), "release_order")
        ops = seal.operations(job["ops"], pairs)
        require(ops["ns"]["operator_wall"] <= item["create_ns"]
                and ops["ns"]["helper_cpu"] <= item["create_ns"] + 2_000_000, "operator_wall")
        if tiled:
            require(ops["ns"]["helper_cpu"] > 0 and ops["counts"]["helpers"] > 0, "unmetered_helper")
        per_job.append({
            "ops": ops, "frames": segment["frames"], "preview": item["preview"], "released": item["released"],
            "ns": {k: item[k + "_ns"] for k in ("issued", "start", "end", "wall", "thread_cpu", "create",
                                                   "decoder_overlap")} | {"released": release},
        })
    first = work[0]
    ns = row["ns"]
    ns.update(
        voice_warm=trace["voice_warm_ns"], voice_cpu=trace["voice_cpu_ns"],
        voice_disposal=trace["disposal_end_ns"] - trace["disposal_begin_ns"],
        cycle_wall=trace["cycle_end_ns"] - trace["cycle_start_ns"], cycle_cpu=trace["cycle_cpu_ns"],
        cycle_to_ready=trace["admitted_to_capture_ns"] - trace["cycle_start_ns"] + ns["capture_to_ready"],
        first_issued=first["issued_ns"], first_queue_wait=first["start_ns"] - first["issued_ns"],
        first_wall=first["wall_ns"], first_create=first["create_ns"], first_caller_cpu=first["thread_cpu_ns"],
        first_helper_cpu=per_job[0]["ops"]["ns"]["helper_cpu"],
        first_private_overlap=max(0, min(first["end_ns"], decision) - first["start_ns"]),
        first_wait_for_approval=max(0, decision - first["end_ns"]),
        first_wait_for_voice=max(0, first["end_ns"] - decision),
        first_release_overhead=releases[0] - max(first["end_ns"], decision),
    )
    for key in ("helper_cpu", "helper_span", "operator_wall", "caller_span", "lane_overlap", "outside_lanes"):
        ns[key] = sum(j["ops"]["ns"][key] for j in per_job)
    ns["tts_caller_plus_helper_cpu"] = ns["tts_cpu"] + ns["helper_cpu"]
    require(ns["tts_caller_plus_helper_cpu"] <= ns["request_cpu"] + 5_000_000, "unaccounted_voice_cpu")
    counts = row["counts"]
    counts.update(voice_jobs=len(work), released_jobs=sum(item["released"] for item in work),
                  dropped_jobs=len(contract.segments) - len(work),
                  false_previews=sum(item["preview"] and not item["released"] for item in work),
                  discarded_jobs=sum(item["discard_ns"] is not None for item in work),
                  discarded_frames=sum(item["generated_frames"] for item in work if not item["released"]),
                  peak_scratch_bytes=max(j["ops"]["counts"]["peak_scratch_bytes"] for j in per_job))
    for name in ("conv", "snake", "helpers", "tiles", "rows", "helper_tiles", "helper_rows", "cells", "helper_cells"):
        counts["candidate_" + name] = sum(j["ops"]["counts"][name] for j in per_job)
    return {"warm": warm, "jobs": per_job, "disposed": True, "library_sha256": trace["library_sha256"],
            "operators_instrumented": tiled}


def summary(rows):
    pairs = []
    for a, b in PAIRS:
        pairs.append({
            "indices": [a, b], "tiles_minus_control_ns": difference(rows[b]["ns"], rows[a]["ns"]),
            "tiles_minus_control_counts": difference(rows[b]["counts"], rows[a]["counts"]),
        })
    groups = {v: [row for row in rows[1:] if row["variant"] == v] for v in VARIANTS}
    require(len(rows) == 9 and tuple(row["variant"] for row in rows) == ORDER, "paired_order")
    medians, worst, totals, counts = {}, {}, {}, {}
    for variant, group in groups.items():
        medians[variant] = {k: median(r["ns"][k] for r in group) for k in rows[0]["ns"]}
        worst[variant] = {k: max(r["ns"][k] for r in group) for k in rows[0]["ns"]}
        totals[variant] = {k: sum(r["ns"][k] for r in group) for k in COSTS}
        counts[variant] = {k: sum(r["counts"][k] for r in group) for k in rows[0]["counts"]
                           if not k.startswith(("peak_", "max_"))}
        counts[variant].update(pushes=252, next_deadlines=248,
                               peak_inflight=max(r["counts"]["peak_inflight"] for r in group),
                               peak_scratch_bytes=max(r["counts"]["peak_scratch_bytes"] for r in group))
    deltas = [pair["tiles_minus_control_ns"]["end_to_ready"] for pair in pairs]
    full = [pair["tiles_minus_control_ns"]["end_to_last_release"] for pair in pairs]
    gates = {
        "median_earlier_150ms": median(deltas) < -150_000_000, "all_earlier": max(deltas) < 0,
        "last_release": max(full) <= 80_000_000, "stall": max(r["ns"]["projected_stall"] for r in rows) == 0,
        "request_cpu": 100 * totals["tiles"]["request_cpu"] <= 125 * totals["control"]["request_cpu"],
        "turn_cpu": 100 * totals["tiles"]["turn_cpu"] <= 110 * totals["control"]["turn_cpu"],
    }
    return {
        "first": rows[0], "warm": rows[1:], "paired": pairs, "warm_median_ns": medians, "warm_total_ns": totals,
        "warm_p95_nearest_rank_ns": worst, "warm_counts": counts, "paired_ready_median_ns": median(deltas),
        "paired_ready_worst_ns": max(deltas), "paired_last_release_worst_ns": max(full),
        "gates": gates, "timing_screen": all(gates.values()),
    }


def replay(model, contract, folder):
    match(model, study="D49", status="matched", plan_sha256=contract.plan, protocol_sha256=seal.PROTOCOL_SHA,
          d48_sha256=seal.PRIOR_SHA, candidate_sha256=contract.candidate, native_sha256=contract.native,
          runtime=contract.runtime, table_receipt_sha256=contract.anchor, signature_sha256=contract.signature,
          playback=False, promotion=False, quality_claim=False, live_latency_claim=False, external_guard_required=True)
    preview.numbers(model, "process_cpu_ns first_admitted_to_ready_ns wall_ns preflight_ns", 1)
    preview.numbers(model, "children_cpu_ns")
    require("error" not in model and len(model["runs"]) == len(model["observations"]) == 9, "incomplete_run")
    setup, points, metal = prior.base.startup(model, contract)
    baseline = metal["before_turns"]["post_clear"]["active_bytes"]
    earliest = sum(setup[k] for k in ("input_read", "listener_setup", "language_setup"))
    files = [folder / f"{i}-preview.wav" for i in range(9)]
    require(set(folder.iterdir()) == set(files) and len({p.stat().st_ino for p in files}) == 9, "wave_set")
    rows, evidence, dimensions = [], [], None
    for i, (variant, trace, observed, path) in enumerate(zip(ORDER, model["runs"], model["observations"], files,
                                                           strict=True)):
        match(trace, index=i, arm="worker", variant=variant, mode="preview", signature_sha256=contract.signature,
              released_streams=i + 1, asr_closed=True)
        preview.numbers(trace, "cycle_start_ns voice_warm_ns voice_cpu_ns disposal_begin_ns disposal_end_ns "
                               "cycle_end_ns cycle_cpu_ns", 1)
        match(trace["lane"], words_sha256=contract.control["words_sha256"])
        row, item = prior.turn(trace, contract, path, baseline)
        require(encoded(observed) == encoded(row) and item["audio"]["segments"] == contract.segments, "d48_mismatch")
        start, origin = trace["cycle_start_ns"], trace["admitted_to_capture_ns"]
        require(earliest <= start and start + trace["voice_warm_ns"] + row["ns"]["setup_to_capture"] <= origin
                and origin + trace["verified_ns"] <= trace["disposal_begin_ns"] <= trace["disposal_end_ns"]
                <= trace["cycle_end_ns"] and trace["voice_cpu_ns"] + trace["turn_cpu_ns"] <= trace["cycle_cpu_ns"],
                "cycle_overlap")
        earliest = trace["cycle_end_ns"]
        voice = speech(trace, row, contract)
        if variant == "tiles":
            shapes = [v["dimensions_sha256"] for v in [voice["warm"], *(j["ops"] for j in voice["jobs"])]]
            require(dimensions is None or dimensions == shapes, "changed_operator_shapes")
            dimensions = shapes
        evidence.append(item | {"variant": variant, "voice": voice})
        rows.append(row | {"variant": variant})
    require(earliest + model["preflight_ns"] <= model["wall_ns"]
            and sum(row["ns"]["cycle_cpu"] for row in rows) <= model["process_cpu_ns"], "total_time")
    start = model["runs"][0]["admitted_to_capture_ns"]
    first = start + rows[0]["ns"]["capture_to_ready"]
    match(model, first_admitted_to_ready_ns=first, voice_warm_ns=rows[0]["ns"]["voice_warm"])
    checked = summary(rows)
    return {
        "study": "D49", "matched": True, "order": list(ORDER), "arm": "worker", "mode": "preview",
        "first_separate": 0, "public_inputs": 1, "turns": 9, "warm_pairs": 4, "playback": False,
        "live_latency_claim": False, "promotion": False, "quality_claim": False,
        "input_samples": contract.baseline["input_samples"], "input_rate": 16000, "input_end_ns": prior.DUE[-1],
        "input_pcm_sha256": contract.baseline["input_pcm_sha256"], "arrival_ns": prior.DUE,
        "primary_ns": "end_to_ready", "origin": "scheduled_end_of_input", "ready": "queue_release",
        "deadline_count": 62, "tail_has_next_deadline": False, "strict_greater": True,
        "generated_count": contract.baseline["generated_count"], "prompt_tokens": contract.baseline["prompt_tokens"],
        "pcm_sha256": contract.baseline["pcm_sha256"], "sample_rate": prior.RATE, "samples": contract.baseline["samples"],
        "signature_sha256": contract.signature, "plan_sha256": contract.plan, "protocol_sha256": seal.PROTOCOL_SHA,
        "d48_sha256": seal.PRIOR_SHA, "d48_pooled": False, "runtime_sha256": contract.runtime,
        "table_receipt_sha256": contract.anchor, "digest_table_sha256": contract.table,
        "digest_table_bytes": contract.table_bytes, "first_admitted_to_ready_ns": first,
        "startup_ns": setup | {"admitted_to_capture": start}, "memory": points, "mlx": metal,
        "total_ns": {k: model[k + "_ns"] for k in ("wall", "preflight", "process_cpu", "children_cpu")},
        "summary": checked, "evidence": evidence, "native_sha256": contract.native,
        "candidate_sha256": contract.candidate, "control_sha256": seal.CONTROL_SHA,
        "failed_gates": sorted(name for name, passed in checked["gates"].items() if not passed),
        "helper_cpu_scope": "native_body_excludes_startup_and_join_process_cpu_includes_both",
        "operator_scope": "candidate_only_zero_control_counters_indicate_no_candidate_invocations",
        "lane_overlap_scope": "wall_interval_intersection_not_simultaneous_CPU_time",
        "voice_setup": "new_session_and_one_warm_phrase_before_every_turn",
        "projection": "no_playback_or_microphone", "unit": "same_clip_repeated",
    }


def collect():
    contract = seal.registration()
    root = seal.OUTPUT / "pace"
    raw, proof = read(root / "model.json", cap=4 * 1024**2), read(seal.OUTPUT / "pace_guard.json")
    model = parse(raw)
    require(raw == encoded(model) + b"\n", "noncanonical_model")
    checked = prior.base.guard(parse(proof), sha(raw), model["wall_ns"])
    return replay(model, contract, root / "replies") | {
        "receipt_sha256": sha(raw), "guard_sha256": sha(proof), "guard_source_sha256": seal.GUARD_SHA,
        "guard": checked, "verifier_sha256": sha(read(Path(__file__))),
    }


def main(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--verify-native", action="store_true")
    args = cli.parse_args(argv)
    os.chdir(ROOT)
    if args.verify_native:
        contract = seal.registration()
        print("D49 native verified", contract.native, "20 cases, 40 byte-identical outputs")
        return
    result = collect()
    raw = preview.encode(result)
    if args.write:
        write_once(RESULT, raw)
    require(read(RESULT, cap=4 * 1024**2) == raw, "aggregate_mismatch")
    print("D49 verified", sha(raw), "median tiles minus control ns", result["summary"]["paired_ready_median_ns"],
          "failed_gates", result["failed_gates"])


if __name__ == "__main__":
    main()
