from __future__ import annotations

from pathlib import Path

from scripts import decode_d48_results as prior
from scripts import decode_d49_seal as seal
from scripts.build_synthesis_cpu import HEADERS
from scripts.decode_d45_results import match, parse, preview
from scripts.reasoning_audio_repair.common import checkpoint, encoded, require, sha, write_once

from .clocks import HEAD, PROMPT, TOTAL, graph_cost, project
from .contract import BUILD, NATIVE, ORDER, OUTPUT, PROTOCOL_SHA, RESULT, SOURCE, protocol, raw, registration
from .guard import preceding
from .native import check_cases, check_route
from .screen import assess


def check_build(data):
    match(data, source_sha256=checkpoint(SOURCE), headers=HEADERS, dylib_sha256=seal.binary(BUILD / seal.LIBRARY),
          control_sha256=seal.CONTROL_SHA, machine="arm64", runtime="1.32.0", compiler_calls=1)
    require(seal.binary(seal.CONTROL / seal.LIBRARY) == seal.CONTROL_SHA != data["dylib_sha256"], "binary_identity")


def authority():
    plan = registration()
    _, history = preceding("pace", plan)
    build, fixture = (history[name][0] for name in ("build", "fixture"))
    check_build(build)
    match(fixture, control_sha256=seal.CONTROL_SHA, headers=HEADERS, dylib_sha256=build["dylib_sha256"],
          seed=49001, machine="arm64", runtime="1.32.0", matched_outputs=120)
    require(check_cases(fixture["cases"]) == fixture["matched_outputs"], "fixtures")
    design = seal.design()
    control = design.policy["control"]
    previous = parse(raw(seal.PLAN.with_name("result.json")))
    match(previous, study="D49", plan_sha256=design.plan, matched=True, public_inputs=1,
          prompt_tokens=PROMPT, generated_count=TOTAL, control_sha256=seal.CONTROL_SHA, order=list(ORDER))
    dimensions = {turn["voice"]["jobs"][0]["ops"]["dimensions_sha256"] for turn in previous["evidence"]
                  if turn["variant"] == "tiles"}
    require(len(dimensions) == 1 and control["offer_after"] == HEAD, "operator_authority")
    contract = prior.registration()
    require(contract.plan == design.previous and contract.baseline["generated_count"] == TOTAL
            and contract.baseline["prompt_tokens"] == PROMPT, "prior_chain")
    contract.plan, contract.native = plan, checkpoint(NATIVE)
    contract.candidate, contract.control = build["dylib_sha256"], control
    contract.segments, contract.dimensions = design.segments, dimensions.pop()
    return contract


def voice(trace, row, contract):
    tiled = trace["variant"] == "tiles"
    match(trace, disposed=True, library_sha256=contract.candidate if tiled else seal.CONTROL_SHA)
    warm = check_route(trace["variant"], -1, trace["warm_scope"], trace["warm_ops"])
    require(warm["ns"]["operator_wall"] <= trace["voice_warm_ns"], "warm_overlap")
    delivery, jobs = trace["delivery"], trace["jobs"]
    match(delivery, status="accepted", terminal="stop", offer_after=contract.control["offer_after"])
    match(delivery["audio"], leading_zeros=0)
    work, releases = delivery["work"], delivery["audio"]["release_ns"]
    decision = delivery["decision_ns"]
    require(len(work) == len(jobs) == len(releases) == len(contract.segments) == 4, "voice_count")
    per_job = []
    for index, (job, item, release, segment) in enumerate(zip(jobs, work, releases, contract.segments, strict=True)):
        match(item, preview=index == 0, released=True, creates=1, generated_frames=segment["frames"], discard_ns=None)
        match(job, preview=index == 0, finished=True, aborted=False, frames=segment["frames"], calls=1,
              thread_cpu_ns=item["thread_cpu_ns"], wall_ns=item["wall_ns"])
        require(max(decision, item["end_ns"]) <= release <= delivery["wall_ns"]
                and (index == 0 or releases[index - 1] <= item["issued_ns"]), "release_order")
        ops = check_route(trace["variant"], index, job["scope"], job["ops"])
        require(ops["ns"]["operator_wall"] <= item["create_ns"]
                and ops["ns"]["helper_cpu"] <= item["create_ns"] + 2_000_000, "operator_wall")
        if tiled and index == 0:
            match(ops, dimensions_sha256=contract.dimensions)
            require(ops["ns"]["helper_cpu"] > 0 and ops["counts"]["helpers"] > 0, "unmetered_helper")
        per_job.append({
            "ops": ops, "records": job["ops"], "scope": job["scope"], "frames": segment["frames"],
            "preview": item["preview"], "released": item["released"],
            "ns": {k: item[k + "_ns"] for k in ("issued", "start", "end", "wall", "thread_cpu", "create",
                                                   "decoder_overlap")} | {"released": release},
        })
    first = work[0]
    ns = row["ns"]
    match(ns, request_to_decision=decision, request_to_ready=releases[0], request_to_private_pcm=first["end_ns"])
    graph = graph_cost(trace["graph"], delivery["steps_ns"], first["issued_ns"])
    require(graph["steps_ns"][-1][1] <= decision and first["issued_ns"] <= first["start_ns"], "terminal_clock")
    ns.update(
        ideal_end_to_ready=project(ns, graph), decision_credit=graph["decision_credit_ns"],
        head_credit=graph["head_credit_ns"], graph_build=sum(graph["build_ns"]),
        prefill_build=graph["build_ns"][0], synchronous_eval=sum(graph["eval_ns"]),
        head_build=sum(graph["build_ns"][:HEAD]), head_eval=sum(graph["eval_ns"][:HEAD]),
    )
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
    return dict(warm=warm, warm_scope=trace["warm_scope"], jobs=per_job, graph=graph, disposed=True,
                library_sha256=trace["library_sha256"], first_preview_instrumented=tiled)


def replay(model, contract, folder):
    match(model, study="D56", status="matched", plan_sha256=contract.plan, protocol_sha256=PROTOCOL_SHA,
          d48_sha256=seal.PRIOR_SHA, candidate_sha256=contract.candidate, native_sha256=contract.native,
          runtime=contract.runtime, table_receipt_sha256=contract.anchor, signature_sha256=contract.signature,
          playback=False, promotion=False, quality_claim=False, live_latency_claim=False, external_guard_required=True)
    preview.numbers(model, "grant_to_worker_ns process_cpu_ns first_admitted_to_ready_ns wall_ns preflight_ns", 1)
    preview.numbers(model, "children_cpu_ns")
    require("error" not in model and len(model["runs"]) == len(model["observations"]) == 9, "incomplete_run")
    setup, points, metal = prior.base.startup(model, contract)
    baseline = metal["before_turns"]["post_clear"]["active_bytes"]
    earliest = sum(setup[k] for k in ("input_read", "listener_setup", "language_setup"))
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
        evidence.append(item | {"variant": variant, "voice": voice(trace, row, contract)})
        rows.append(row | {"variant": variant})
    require(earliest + model["preflight_ns"] <= model["wall_ns"]
            and sum(row["ns"]["cycle_cpu"] for row in rows) <= model["process_cpu_ns"], "total_time")
    start = model["runs"][0]["admitted_to_capture_ns"]
    first = start + rows[0]["ns"]["capture_to_ready"]
    grant_to_admitted = model["grant_to_worker_ns"] + model["preflight_ns"]
    match(model, first_admitted_to_ready_ns=first, voice_warm_ns=rows[0]["ns"]["voice_warm"])
    checked = assess(rows)
    return {
        "study": "D56", "matched": True, "order": list(ORDER), "arm": "worker", "mode": "preview",
        "first_separate": 0, "public_inputs": 1, "turns": 9, "warm_pairs": 4, "playback": False,
        "live_latency_claim": False, "promotion": False, "quality_claim": False,
        "input_samples": contract.baseline["input_samples"], "input_rate": 16000, "input_end_ns": prior.DUE[-1],
        "input_pcm_sha256": contract.baseline["input_pcm_sha256"], "arrival_ns": prior.DUE,
        "primary_ns": "end_to_ready", "origin": "scheduled_end_of_input", "ready": "queue_release",
        "deadline_count": 62, "tail_has_next_deadline": False, "strict_greater": True,
        "generated_count": contract.baseline["generated_count"], "prompt_tokens": contract.baseline["prompt_tokens"],
        "pcm_sha256": contract.baseline["pcm_sha256"], "sample_rate": prior.RATE, "samples": contract.baseline["samples"],
        "signature_sha256": contract.signature, "plan_sha256": contract.plan, "protocol_sha256": PROTOCOL_SHA,
        "d48_sha256": seal.PRIOR_SHA, "d48_pooled": False, "runtime_sha256": contract.runtime,
        "table_receipt_sha256": contract.anchor, "digest_table_sha256": contract.table,
        "digest_table_bytes": contract.table_bytes, "first_admitted_to_ready_ns": first,
        "startup_ns": setup | {"admitted_to_capture": start, "guard_grant_to_admitted": grant_to_admitted,
                               "guard_grant_to_capture": grant_to_admitted + start,
                               "guard_grant_to_first_release": grant_to_admitted + first},
        "memory": points, "mlx": metal,
        "total_ns": {k: model[k + "_ns"] for k in ("wall", "preflight", "process_cpu", "children_cpu")},
        "summary": checked, "evidence": evidence, "native_sha256": contract.native,
        "candidate_sha256": contract.candidate, "control_sha256": seal.CONTROL_SHA,
        "failed_gates": sorted(name for name, passed in checked["gates"].items() if not passed),
        "helper_cpu_scope": "native_body_excludes_startup_and_join_process_cpu_includes_both",
        "operator_scope": "candidate_first_preview_only_zero_helper_counters_are_not_serial_costs",
        "lane_overlap_scope": "wall_interval_intersection_not_simultaneous_CPU_time",
        "voice_setup": "new_session_and_one_warm_phrase_before_every_turn",
        "projection": "fixed_duration_host_build_overlap_on_tiles_only", "unit": "same_clip_repeated",
        "lookahead_implemented": False, "d49_pooled": False, "prior_reference": "identity_only",
        "forecast": protocol()["forecast"], "gates": protocol()["gates"],
        "operator_fields": ["channels", "frames", "taps", "dilation", "pieces", "helper_pieces", "helper_cells",
                            "helper_cpu_ns", "helper_span_ns", "wall_ns", "caller_span_ns", "overlap_ns"],
        "graph_fields": ["width", "array_entry_ns", "eval_entry_ns", "eval_exit_ns"],
    }


def collect(history, report):
    contract = authority()
    model, proof = history["pace"]
    checked = prior.base.guard(proof, checkpoint(OUTPUT / "pace/receipt.json"), model["wall_ns"])
    result = replay(model, contract, OUTPUT / "pace/replies") | {
        "receipt_sha256": proof["receipt"], "guard_sha256": checkpoint(OUTPUT / "pace/guard.json"),
        "guard_source_sha256": seal.GUARD_SHA, "guard": checked, "verifier_sha256": checkpoint(Path(__file__)),
    }
    payload = preview.encode(result)
    if report["phase"] == "export":
        require(not RESULT.exists(), "already_exported")
        write_once(RESULT, payload)
    require(raw(RESULT) == payload, "result_replay")
    report.update(result_sha256=sha(payload), decision=result["summary"]["decision"])
