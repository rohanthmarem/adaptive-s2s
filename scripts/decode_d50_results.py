from __future__ import annotations

import argparse
import os
from pathlib import Path

from scripts import decode_d48_results as prior
from scripts import decode_d50_seal as seal
from scripts.decode_d45_results import match, parse, preview, read
from scripts.decode_d49_results import ORDER, speech, summary
from scripts.reasoning_audio_repair.common import ROOT, encoded, pin, require, sha, write_once


RESULT = seal.PLAN.with_name("result.json")


def partition(records, ops):
    totals = {}
    for label, conv in (("affine", False), ("conv", True)):
        selected = [r for r in records if bool(r[2]) == conv]
        totals[label] = {
            "calls": len(selected), "cells": sum(r[0] * r[1] for r in selected),
            "helper_cells": sum(r[6] for r in selected), "helper_cpu_ns": sum(r[7] for r in selected),
            "operator_wall_ns": sum(r[9] for r in selected), "overlap_ns": sum(r[11] for r in selected),
            "outside_lanes_ns": sum(r[9] - r[10] - r[8] + r[11] for r in selected),
        }
    for key in ("helper_cpu", "operator_wall", "outside_lanes"):
        require(sum(t[key + "_ns"] for t in totals.values()) == ops["ns"][key], "lane_totals")
    require(sum(t["cells"] for t in totals.values()) == ops["counts"]["cells"], "work_totals")
    scratch = max((r[1] * 8 for r in records if r[2] == 0), default=0)
    require(scratch <= 8_000_000, "affine_scratch")
    ops["counts"]["peak_affine_scratch_bytes"] = scratch
    ops["counts"]["peak_scratch_bytes"] = max(scratch, ops["counts"]["peak_scratch_bytes"])
    ops["ordered_dimensions_sha256"] = pin([r[:4] for r in records])
    ops["by_operator"] = totals


def attribute(trace, row, voice, contract):
    match(trace, graph_sha256=seal.GRAPHS[trace["variant"]])
    preview.numbers(trace, "session_ns session_cpu_ns", 1)
    require(trace["session_ns"] + voice["warm"]["ns"]["operator_wall"] <= trace["voice_warm_ns"]
            and trace["session_cpu_ns"] <= trace["voice_cpu_ns"], "session_clocks")
    voice["graph_sha256"] = trace["graph_sha256"]
    partition(trace["warm_ops"], voice["warm"])
    jobs = [j["ops"] for j in voice["jobs"]]
    for job, ops in zip(trace["jobs"], jobs, strict=True):
        partition(job["ops"], ops)
    if trace["variant"] == "tiles":
        require([op["dimensions_sha256"] for op in [voice["warm"], *jobs]] == contract.dimensions,
                "d49_shapes")
    ns, counts = row["ns"], row["counts"]
    ns.update(session=trace["session_ns"], session_cpu=trace["session_cpu_ns"],
              warm_excluding_session=trace["voice_warm_ns"] - trace["session_ns"],
              warm_cpu_excluding_session=trace["voice_cpu_ns"] - trace["session_cpu_ns"])
    for kind in ("affine", "conv"):
        work = [op["by_operator"][kind] for op in jobs]
        for timing in ("operator_wall", "helper_cpu", "outside_lanes"):
            ns[kind + "_" + timing] = sum(w[timing + "_ns"] for w in work)
            ns["first_" + kind + "_" + timing] = work[0][timing + "_ns"]
    counts["peak_scratch_bytes"] = max(o["counts"]["peak_scratch_bytes"] for o in jobs)
    counts["nominal_intermediate_bytes_removed"] = 16 * sum(o["by_operator"]["affine"]["cells"] for o in jobs)


def replay(model, contract, folder):
    match(model, study="D50", status="matched", plan_sha256=contract.plan, protocol_sha256=seal.PROTOCOL_SHA,
          d49_sha256=seal.CONTEXT_SHA, MLX_ENABLE_TF32="0",
          d48_sha256=seal.PRIOR_SHA, candidate_sha256=contract.candidate, native_sha256=contract.native,
          runtime=contract.runtime, table_receipt_sha256=contract.anchor, signature_sha256=contract.signature,
          playback=False, promotion=False, quality_claim=False, live_latency_claim=False, external_guard_required=True)
    preview.numbers(model, "process_cpu_ns first_admitted_to_ready_ns wall_ns preflight_ns "
                           "graph_validation_ns graph_validation_cpu_ns graph_recheck_ns graph_recheck_cpu_ns", 1)
    preview.numbers(model, "children_cpu_ns")
    require("error" not in model and len(model["runs"]) == len(model["observations"]) == 9, "incomplete_run")
    setup, points, metal = prior.base.startup(model, contract)
    baseline = metal["before_turns"]["post_clear"]["active_bytes"]
    earliest = model["graph_validation_ns"] + sum(setup[k] for k in ("input_read", "listener_setup", "language_setup"))
    files = [folder / f"{i}-preview.wav" for i in range(9)]
    require(set(folder.iterdir()) == set(files) and len({p.stat().st_ino for p in files}) == 9, "wave_set")
    rows, evidence = [], []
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
        attribute(trace, row, voice, contract)
        evidence.append(item | {"variant": variant, "voice": voice})
        rows.append(row | {"variant": variant})
    graph_cpu = model["graph_validation_cpu_ns"] + model["graph_recheck_cpu_ns"]
    require(earliest + model["preflight_ns"] + model["graph_recheck_ns"] <= model["wall_ns"]
            and graph_cpu + sum(row["ns"]["cycle_cpu"] for row in rows) <= model["process_cpu_ns"], "total_time")
    start = model["runs"][0]["admitted_to_capture_ns"]
    first = start + rows[0]["ns"]["capture_to_ready"]
    match(model, first_admitted_to_ready_ns=first, voice_warm_ns=rows[0]["ns"]["voice_warm"])
    checked = summary(rows)
    for variant, totals in checked["warm_total_ns"].items():
        for key in ("session", "session_cpu", "affine_operator_wall", "conv_operator_wall",
                    "affine_helper_cpu", "conv_helper_cpu", "first_affine_operator_wall", "first_conv_operator_wall"):
            totals[key] = sum(r["ns"][key] for r in rows[1:] if r["variant"] == variant)
    return {
        "study": "D50", "matched": True, "order": list(ORDER), "arm": "worker", "mode": "preview",
        "first_separate": 0, "public_inputs": 1, "turns": 9, "warm_pairs": 4, "playback": False,
        "live_latency_claim": False, "promotion": False, "quality_claim": False,
        "input_samples": contract.baseline["input_samples"], "input_rate": 16000, "input_end_ns": prior.DUE[-1],
        "input_pcm_sha256": contract.baseline["input_pcm_sha256"], "arrival_ns": prior.DUE,
        "primary_ns": "end_to_ready", "origin": "scheduled_end_of_input", "ready": "queue_release",
        "deadline_count": 62, "tail_has_next_deadline": False, "strict_greater": True,
        "generated_count": contract.baseline["generated_count"], "prompt_tokens": contract.baseline["prompt_tokens"],
        "pcm_sha256": contract.baseline["pcm_sha256"], "sample_rate": prior.RATE,
        "samples": contract.baseline["samples"],
        "signature_sha256": contract.signature, "plan_sha256": contract.plan, "protocol_sha256": seal.PROTOCOL_SHA,
        "d48_sha256": seal.PRIOR_SHA, "d48_pooled": False, "runtime_sha256": contract.runtime,
        "d49_sha256": seal.CONTEXT_SHA, "d49_pooled": False, "MLX_ENABLE_TF32": "0",
        "variant_tiles": "D50_fused_affine_plus_tiles", "graph_sha256": seal.GRAPHS,
        "offline_graph_setup": contract.graph_setup, "session_cost_included_in_voice_warm": True,
        "traffic_scope": "nominal_float32_intermediate_reads_and_writes_not_hardware_counters",
        "table_receipt_sha256": contract.anchor, "digest_table_sha256": contract.table,
        "digest_table_bytes": contract.table_bytes, "first_admitted_to_ready_ns": first,
        "startup_ns": setup | {"admitted_to_capture": start, "graph_validation": model["graph_validation_ns"],
                               "graph_validation_cpu": model["graph_validation_cpu_ns"]},
        "memory": points, "mlx": metal,
        "post_release_ns": {"graph_recheck": model["graph_recheck_ns"],
                            "graph_recheck_cpu": model["graph_recheck_cpu_ns"]},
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
    previous = read(seal.CONTEXT)
    require(sha(previous) == seal.CONTEXT_SHA, "changed_context")
    context = parse(previous)["summary"]
    return replay(model, contract, root / "replies") | {
        "d49_context": {k: context[k] for k in ("paired_ready_median_ns", "paired_ready_worst_ns",
                                                 "paired_last_release_worst_ns", "warm_total_ns", "gates")},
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
        print("D50 native verified", contract.native, "20 cases, 40 byte-identical outputs")
        return
    result = collect()
    raw = preview.encode(result)
    if args.write:
        write_once(RESULT, raw)
    require(read(RESULT, cap=4 * 1024**2) == raw, "aggregate_mismatch")
    print("D50 verified", sha(raw), "median tiles minus control ns", result["summary"]["paired_ready_median_ns"],
          "failed_gates", result["failed_gates"])


if __name__ == "__main__":
    main()
