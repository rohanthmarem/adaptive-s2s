from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from scripts import decode_d45_results as audit
from scripts import decode_d48_results as lane
from scripts import decode_d49_seal as seal
from scripts.decode_d45_results import match, preview
from scripts.decode_d56.clocks import graph_cost
from scripts.decode_d56.native import check_route
from scripts.reasoning_audio_repair.common import checkpoint, encoded, pin, require, sha, write_once

from . import reference
from .audio import RATE, without_new_pause
from .contract import GUARD, ORDER, OUTPUT, PROTOCOL_SHA, RESULT, protocol, raw
from .metrics import assess, disposition
from .pace import authority


def operators(variant, index, job):
    if variant != "clause":
        return check_route(variant, index, job["scope"], job["ops"])
    require(0 <= index < 5 and encoded(job["scope"]) == encoded([int(index == 0), 48, 48]), "clause_scope")
    return seal.operations(job["ops"], 48 if index == 0 else 0)


def voice(trace, row, contract, parts):
    variant = trace["variant"]
    tiled, cut = variant != "control", variant == "clause"
    match(trace, disposed=True, library_sha256=contract.candidate if tiled else seal.CONTROL_SHA)
    warm = check_route("tiles" if tiled else "control", -1, trace["warm_scope"], trace["warm_ops"])
    require(warm["ns"]["operator_wall"] <= trace["voice_warm_ns"], "warm_overlap")
    delivery = trace["delivery"]
    work, jobs = delivery["work"], trace["jobs"]
    releases = delivery["audio"]["release_ns"]
    decision, first = delivery["decision_ns"], work[0]
    n = 5 if cut else 4
    require(len(work) == len(jobs) == len(releases) == len(parts) == n, "job_coverage")
    costs = []
    for index, (job, item, release, segment) in enumerate(zip(jobs, work, releases, parts, strict=True)):
        match(item, preview=index == 0, released=True, creates=1, generated_frames=segment["frames"], discard_ns=None)
        match(job, preview=index == 0, finished=True, aborted=False, frames=segment["frames"], calls=1,
              thread_cpu_ns=item["thread_cpu_ns"], wall_ns=item["wall_ns"])
        require(max(decision, item["end_ns"]) <= release <= delivery["wall_ns"]
                and (not index or releases[index - 1] <= item["issued_ns"]), "release_order")
        cost = operators(variant, index, job)
        require(cost["ns"]["operator_wall"] <= item["create_ns"]
                and cost["ns"]["helper_cpu"] <= item["create_ns"] + 2_000_000, "operator_wall")
        if tiled and not index:
            if not cut:
                match(cost, dimensions_sha256=contract.dimensions)
            require(cost["ns"]["helper_cpu"] > 0 and cost["counts"]["helpers"] > 0, "unmetered_helper")
        costs.append(dict(ops=cost, scope=job["scope"], frames=segment["frames"], preview=item["preview"],
                          ns={k: item[k + "_ns"] for k in ("issued", "start", "end", "wall", "thread_cpu",
                                                            "create", "decoder_overlap")} | {"release": release}))
    ns = row["ns"]
    match(ns, request_to_decision=decision, request_to_ready=releases[0], request_to_private_pcm=first["end_ns"])
    marker = trace["natural_marker_ns"] if cut else first["issued_ns"]
    graph = graph_cost(trace["graph"], delivery["steps_ns"], marker)
    require(graph["steps_ns"][-1][1] <= decision and first["issued_ns"] <= first["start_ns"]
            and (not cut or first["issued_ns"] < marker), "private_clock")
    ns.update(
        graph_build=sum(graph["build_ns"]), prefill_build=graph["build_ns"][0],
        synchronous_eval=sum(graph["eval_ns"]), voice_warm=trace["voice_warm_ns"], voice_cpu=trace["voice_cpu_ns"],
        voice_disposal=trace["disposal_end_ns"] - trace["disposal_begin_ns"],
        cycle_wall=trace["cycle_end_ns"] - trace["cycle_start_ns"], cycle_cpu=trace["cycle_cpu_ns"],
        cycle_to_ready=trace["admitted_to_capture_ns"] - trace["cycle_start_ns"] + ns["capture_to_ready"],
        end_to_private_pcm=trace["request_ns"] + first["end_ns"] - lane.DUE[-1],
        end_to_trial_readback_verified=trace["verified_ns"] - lane.DUE[-1],
        natural_marker=marker, first_issued=first["issued_ns"], lead_to_natural=marker - first["issued_ns"],
        issue_to_approval=decision - first["issued_ns"], first_queue_wait=first["start_ns"] - first["issued_ns"],
        first_wall=first["wall_ns"], first_create=first["create_ns"], first_caller_cpu=first["thread_cpu_ns"],
        first_helper_cpu=costs[0]["ops"]["ns"]["helper_cpu"],
        first_private_overlap=max(0, min(first["end_ns"], decision) - first["start_ns"]),
        first_wait_for_approval=max(0, decision - first["end_ns"]),
        first_wait_for_voice=max(0, first["end_ns"] - decision),
        first_release_overhead=releases[0] - max(first["end_ns"], decision),
        stall_without_new_pause=without_new_pause(releases, parts) if cut else ns["projected_stall"],
        audio_duration=delivery["audio"]["frames"] * 10**9 // RATE,
        first_to_last_release=releases[-1] - releases[0],
    )
    ns["end_to_playout_end"] = ns["end_to_ready"] + ns["audio_duration"] + ns["projected_stall"]
    for key in ("helper_cpu", "helper_span", "operator_wall", "caller_span", "lane_overlap", "outside_lanes"):
        ns[key] = sum(j["ops"]["ns"][key] for j in costs)
    ns["tts_caller_plus_helper_cpu"] = ns["tts_cpu"] + ns["helper_cpu"]
    require(ns["tts_caller_plus_helper_cpu"] <= ns["request_cpu"] + 5_000_000, "unaccounted_voice_cpu")
    counts = row["counts"]
    counts.update(voice_jobs=n, released_jobs=sum(item["released"] for item in work), dropped_jobs=n - len(work),
                  false_previews=sum(item["preview"] and not item["released"] for item in work),
                  discarded_jobs=sum(item["discard_ns"] is not None for item in work),
                  discarded_frames=sum(item["generated_frames"] for item in work if not item["released"]),
                  fallback=int(cut and trace["selection"]["route"] != "clause"),
                  rejected=int(delivery["status"] != "accepted"),
                  peak_scratch_bytes=max(j["ops"]["counts"]["peak_scratch_bytes"] for j in costs))
    return dict(warm=warm, jobs=costs, first_preview_instrumented=tiled, library_sha256=trace["library_sha256"],
                steps_ns=graph["steps_ns"], marks_ns=graph["marks_ns"], disposed=True)


def review_turn(trace, contract, path, baseline, observed, screen):
    language = reference.language_signature(trace, contract)
    cut = trace["variant"] == "clause"
    if cut:
        match(trace, selection=screen["selection"])
        oracle = screen["reference"]
        signature = reference.render_signature(language, trace["selection"], oracle)
        parts = [{k: part[k] for k in ("frames", "pcm", "leading_zeros")} for part in oracle["parts"]]
        expected_offer = trace["selection"]["prefix_after"]
    else:
        require("selection" not in trace and "natural_marker_ns" not in trace, "control_path")
        signature, parts = language, contract.segments
        expected_offer = contract.control["offer_after"]
    match(trace["delivery"], offer_after=expected_offer, terminal="stop", status="accepted", native_status="candidate")
    view = reference.delivery_view(trace, signature)
    playback = SimpleNamespace(signature=pin(signature), baseline=signature)
    row, item = lane.turn(view, playback, path, baseline)
    require(encoded(observed) == encoded(row) and item["audio"]["segments"] == parts, "observation_parity")
    speech = voice(trace, row, contract, parts)
    label = {"variant": trace["variant"]}
    return row | label, item | label | {"voice": speech, "render_sha256": pin(signature),
                                        "original_signature_sha256": contract.signature}


def review(record, proof, contract, screen):
    stage = record["phase"]
    order = ORDER if stage == "pace" else ORDER[:1]
    match(record, study="D59", status="matched", plan_sha256=contract.plan, protocol_sha256=PROTOCOL_SHA,
          d48_sha256=seal.PRIOR_SHA, candidate_sha256=contract.candidate, native_sha256=contract.native,
          runtime=contract.runtime, table_receipt_sha256=contract.anchor, signature_sha256=contract.signature,
          playback=False, promotion=False, quality_claim=False, live_latency_claim=False, external_guard_required=True)
    preview.numbers(record, "grant_to_worker_ns process_cpu_ns first_admitted_to_ready_ns wall_ns preflight_ns", 1)
    preview.numbers(record, "children_cpu_ns")
    runs = record["runs"]
    require(len(runs) == len(record["observations"]) == len(order)
            and encoded(disposition(runs, len(order))) == encoded(record["disposition"]), "attempt_coverage")
    root = OUTPUT / stage
    guard = audit.guard(proof, stage, checkpoint(root / "receipt.json"), record["wall_ns"])
    setup, points, metal = lane.base.startup(record, contract)
    baseline = metal["before_turns"]["post_clear"]["active_bytes"]
    earliest = sum(setup[k] for k in ("input_read", "listener_setup", "language_setup"))
    folder = root / "replies"
    files = [folder / f"{i}-preview.wav" for i in range(len(order))]
    expected = set(files)
    if stage == "screen" and "reference" in screen:
        expected.add(folder / "oracle.wav")
    require(set(folder.iterdir()) == expected and len({p.stat().st_ino for p in expected}) == len(expected),
            "wave_set")
    rows, evidence = [], []
    for i, (variant, trace, observed, path) in enumerate(zip(order, runs, record["observations"], files, strict=True)):
        match(trace, index=i, arm="worker", variant=variant, mode="preview", released_streams=i + 1, asr_closed=True)
        preview.numbers(trace, "cycle_start_ns voice_warm_ns voice_cpu_ns disposal_begin_ns disposal_end_ns "
                               "cycle_end_ns cycle_cpu_ns", 1)
        match(trace["lane"], words_sha256=contract.control["words_sha256"])
        row, item = review_turn(trace, contract, path, baseline, observed, screen)
        start, origin = trace["cycle_start_ns"], trace["admitted_to_capture_ns"]
        require(earliest <= start and start + trace["voice_warm_ns"] + row["ns"]["setup_to_capture"] <= origin
                and origin + trace["verified_ns"] <= trace["disposal_begin_ns"] <= trace["disposal_end_ns"]
                <= trace["cycle_end_ns"] and trace["voice_cpu_ns"] + trace["turn_cpu_ns"] <= trace["cycle_cpu_ns"],
                "cycle_overlap")
        earliest = trace["cycle_end_ns"]
        evidence.append(item)
        rows.append(row)
    require(earliest + record["preflight_ns"] <= record["wall_ns"]
            and sum(row["ns"]["cycle_cpu"] for row in rows) <= record["process_cpu_ns"], "total_time")
    first_capture = runs[0]["admitted_to_capture_ns"]
    first = first_capture + rows[0]["ns"]["capture_to_ready"]
    match(record, first_admitted_to_ready_ns=first, voice_warm_ns=rows[0]["ns"]["voice_warm"])
    grant = record["grant_to_worker_ns"] + record["preflight_ns"]
    summary = assess(rows, protocol()) if stage == "pace" else dict(first=rows[0])
    if stage == "pace":
        shapes = {item["voice"]["jobs"][0]["ops"]["dimensions_sha256"] for item in evidence
                  if item["variant"] == "clause"}
        require(len(shapes) == 1, "changed_prefix_graph")
    return dict(
        summary=summary, order=list(order), disposition=record["disposition"], evidence=evidence,
        guard=guard, guard_sha256=checkpoint(root / "guard.json"), receipt_sha256=proof["receipt"],
        memory=points, mlx=metal,
        startup_ns=setup | dict(admitted_to_capture=first_capture, admitted_to_ready=first,
                                guard_grant_to_admitted=grant, guard_grant_to_first_release=grant + first),
        total_ns={k: record[k + "_ns"] for k in ("wall", "preflight", "process_cpu", "children_cpu")},
    )


def collect(history, report):
    contract = authority()
    screen = history["screen"][0]
    oracle = reference.check(screen, contract)
    require(("pace" in history) == screen["pace_allowed"], "pilot_gate")
    probe = review(*history["screen"], contract, screen)
    timing = review(*history["pace"], contract, screen) if "pace" in history else None
    decision = screen["decision"]
    if timing:
        decision = "qualified_for_review" if timing["summary"]["passed"] else "timing_veto"
    result = dict(
        study="D59", plan_sha256=contract.plan, protocol_sha256=PROTOCOL_SHA, prior=protocol()["prior"],
        guard_source_sha256=checkpoint(GUARD), verifier_sha256=checkpoint(Path(__file__)),
        synthetic_tests=history["synthetic"][0]["tests"],
        synthetic_guard_sha256=checkpoint(OUTPUT / "synthetic/guard.json"),
        synthetic_receipt_sha256=history["synthetic"][1]["receipt"],
        exposed_recordings=1, independent_units=1, unique_language_targets=1, input_samples=79680,
        generated_count=69, prompt_tokens=44, signature_sha256=contract.signature,
        candidate_sha256=contract.candidate, native_sha256=contract.native, control_sha256=seal.CONTROL_SHA,
        sample_rate=RATE, primary_ns="end_to_ready", origin="scheduled_input_end", arrival_ns=lane.DUE,
        prior_timing_for_bound_only=True, prior_pooled=False, first_separate=0,
        queue_gate="full_native_acceptance_and_nonzero_PCM",
        trial_verification="post_delivery_independent_WAV_readback",
        natural_marker="original_issue_for_controls_suppressed_offer_for_clause",
        recording_gate=dict(attempts=1, eligible_prefix=int(screen["selection"]["route"] == "clause"),
                            missing_prefix=int(screen["selection"]["prefix_after"] is None),
                            fallback=int(screen["selection"]["route"] == "natural"),
                            screen_rejected=int(not screen["pace_allowed"]), decision=screen["decision"]),
        live_latency_claim=False, quality_claim=False, promotion=False, quantization=False, playback=False,
        selection=screen["selection"], bound=screen["upper"], reference_costs=None if oracle is None else {
            k: oracle[k] for k in ("warm_ns", "cpu_ns", "wall_ns", "wave_sha256")},
        audio=screen["audio_check"], screen=probe, timing=timing, decision=decision,
    )
    payload = preview.encode(result)
    if report["phase"] == "export":
        require(not RESULT.exists(), "already_exported")
        write_once(RESULT, payload)
    require(raw(RESULT) == payload, "aggregate_replay")
    report.update(result_sha256=sha(payload), decision=decision)
