from __future__ import annotations

import gc
import os
import resource
import signal
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter_ns, process_time_ns

from scripts.decode_d47 import registration as d47_registration
from scripts.reasoning_audio_repair.common import (
    Rejected,
    checkpoint,
    encoded,
    pin,
    require,
)

from .contract import (
    ASR_CAPACITY,
    CACHE_LIMIT_BYTES,
    FRAMES,
    FULL_TURN_BUDGET,
    OFFER,
    ORDER,
    OUTPUT,
    RATE,
    ROOT,
    SOURCE,
    STAGES,
    baseline,
    protocol,
    protocol_sha256,
    read,
    registration,
    save,
)
from .guard import admitted, preceding
from .mtp import FullTurnStreams, full_turn_measured, verified_full_turn_path


@contextmanager
def bind_asr_capacity(capacity=ASR_CAPACITY):
    from scripts import decode_d48_lane, decode_d48_metrics
    from scripts.reasoning_audio_repair.slim_pilot import bind

    with bind(decode_d48_lane, "CAPACITY", capacity), bind(decode_d48_metrics, "CAPACITY", capacity):
        yield


def authority():
    from scripts import decode_d49_seal as seal
    from scripts.decode_d56.contract import BUILD, NATIVE

    spec = protocol()
    auth = spec["authority"]
    d56 = baseline()
    native = read(ROOT / NATIVE)
    dylib_sha = seal.binary(BUILD / seal.LIBRARY)
    require(
        dylib_sha == auth["d56_candidate_sha256"] == d56["candidate_sha256"] == native["dylib_sha256"],
        "d56_candidate_dylib",
    )
    contract = d47_registration()
    require(
        contract.signature == auth["signature_sha256"]
        and contract.baseline["pcm_sha256"] == auth["pcm_sha256"]
        and contract.baseline["samples"] == FRAMES,
        "d47_authority",
    )
    contract.candidate = dylib_sha
    contract.segments = d56["evidence"][0]["audio"]["segments"]
    contract.control = {"offer_after": OFFER, "words_sha256": auth["words_sha256"]}
    contract.dimensions = auth["dimensions_sha256"]
    return contract


def _turn_record(trace, row, *, is_audit, d63_arm):
    decoder = trace["decoder"]
    audio = trace["delivery"]["audio"]
    is_clause = d63_arm == "tiles_clip_clause"
    record = {
        "index": trace["index"],
        "d63_arm": d63_arm,
        "variant": trace["variant"],
        "audit": is_audit,
        "mode": trace["mode"],
        "arm": trace["arm"],
        "token_sha256": decoder["token_sha256"],
        "text_sha256": decoder["text_sha256"],
        "sentence_sha256": list(decoder["sentence_sha256"]),
        "offer_after": row["offer_after"],
        "signature_sha256": trace["signature_sha256"],
        "pcm_sha256": audio["pcm"],
        "frames": audio["frames"],
        "sample_rate": RATE,
        "segments": [
            {k: seg[k] for k in ("text", "words", "frames", "pcm", "leading_zeros")}
            for seg in audio["segments"]
        ],
        "wav_readback": True,
        "wave_sha256": trace["wave_sha256"],
        "words_sha256": row["words_sha256"],
        "counts": row["counts"],
        "ns": row["ns"],
        "mtp": trace["mtp"],
        "audio_desc": trace["audio_desc"],
        "retained_mlx_delta_bytes": trace["retained_mlx_delta_bytes"],
    }
    if is_clause:
        record.update(
            selection=trace["selection"],
            natural_marker_ns=trace["natural_marker_ns"],
            render_signature_sha256=trace["render_signature_sha256"],
            clause_dimensions_sha256=trace["clause_dimensions_sha256"],
            stall_without_new_pause_ns=trace["stall_without_new_pause_ns"],
        )
    return record


def _cycle(
    agent,
    native_streams,
    owner,
    weights,
    engine,
    streams,
    payload,
    contract,
    folder,
    admitted_ns,
    meter,
    trace,
    baseline_mem,
    previous_trace,
    *,
    is_clause,
    is_audit,
    native_count,
):
    import mlx.core as mx

    from inkling_duplex.sentence_preview import OnsetKokoro, OnsetSession, _assemble
    from scripts import decode_d47 as paced
    from scripts import decode_d48 as lane
    from scripts import decode_d49 as tiles
    from scripts import decode_d49_seal as seal
    from scripts import v6_call as calls
    from scripts.decode_d56.contract import BUILD
    from scripts.decode_d56.native import check_route, routed_voice
    from scripts.decode_d58.audit import common, verify_shadow
    from scripts.decode_d58.draft import agreement
    from scripts.decode_d58.policy import CLIP, VOCAB
    from scripts.decode_d59.audio import describe
    from scripts.decode_d59.dispatch import Delivery
    from scripts.decode_d59.pace import clause_voice
    from scripts.reasoning_audio_repair.slim_pilot import bind
    from scripts.v6_attention_reply import hard_cue

    from .clause import ClipClauseRequest, verify_clause_delivery

    require(calls.KOKORO.resolve() == seal.CONTROL and not meter.read(), "voice_crossover")
    trace["library_sha256"] = seal.binary(BUILD / seal.LIBRARY)
    require(trace["library_sha256"] == contract.candidate, "changed_library")
    orig_measure = paced.measure
    orig_verify = paced.verify_delivery
    orig_timings = paced.timings

    def clause_timings(record, signature):
        require(record["render_signature_sha256"] == pin(signature), "render_signature")
        view = record | {"decoder": record["decoder"] | {"sentence_sha256": signature["sentence_sha256"]}}
        return orig_timings(view, signature)

    def measure_turn(session, transcript, current_trace, origin):
        if not is_clause:
            trial, prompt, pcm = orig_measure(session, transcript, current_trace, origin)
            current_trace["audio_desc"] = describe(pcm, current_trace["delivery"]["audio"]["segments"])
            current_trace["mtp"] = {
                "arm": "native",
                "budget": 0,
                "full_turn": False,
                "preview_retire_calls": 0,
                "paired_calls": 0,
                "trajectory_sha256": pin([]),
            }
            return trial, prompt, pcm

        require(current_trace["asr_closed"] is True, "recognizer_open")
        code = hard_cue("audio", current_trace["cue"]["code"])
        turn_agent = session.agent
        prompt = turn_agent.render(
            system_prompt=turn_agent.system, history=[], user_text=transcript.strip(), num_audio_tokens=0
        )
        require(1 <= len(prompt) <= 224, "prompt_length")
        trial = ClipClauseRequest(session, current_trace["mode"], Delivery())
        clip_streams = FullTurnStreams(
            owner, weights, engine, trial, "clip", is_audit, budget=FULL_TURN_BUDGET
        )
        calls_before = engine.calls
        with bind(turn_agent, "generator", clip_streams):
            delivery = current_trace["delivery"] = trial.run(prompt, code)
        current_trace["request_ns"] = trial.start - origin
        require(
            delivery["status"] == "accepted"
            and trial.preview_retire_calls == 0
            and trial.choice is not None
            and trial.choice.route == "clause"
            and trial.choice.reason == "clause"
            and type(delivery["offer_after"]) is int
            and 0 < delivery["offer_after"] < OFFER
            and trial.offer_ns is not None
            and trial.natural_marker_ns is not None
            and trial.offer_ns < trial.natural_marker_ns <= delivery["decision_ns"],
            "clip_clause_delivery",
        )
        guide = clip_streams.guide
        require(
            guide is not None
            and guide.closed
            and guide.terminal
            and guide.disabled
            and guide.cache is guide.pending is None
            and not guide.shifts
            and guide.draft.cache is None
            and len(guide.kinds) == delivery["generated"]
            and len(guide.guesses) == guide.attempts
            and guide.attempts <= FULL_TURN_BUDGET,
            "clip_clause_disposal",
        )
        verified_full_turn_path(trial.observed, guide, CLIP, budget=FULL_TURN_BUDGET)
        mtp_trace = [guide.kinds, guide.guesses, [[r["shift"], r["match"], r["used"]] for r in guide.checks]]
        paired_calls = engine.calls - calls_before
        require(paired_calls == 151 * guide.attempts, "clip_paired_calls")
        fields = (
            "prompt_sha256",
            "prompt_tokens",
            "code",
            "token_sha256",
            "generated_count",
            "text_sha256",
            "sentence_sha256",
            "eligible",
            "repeated_trigrams",
        )
        from scripts.decode_d45_delivery import accepted

        ident = accepted(prompt, code, trial.observed, trial.text, trial.native, contract.baseline)
        ident_sha = pin({k: ident[k] for k in fields})
        mtp_row = {
            "arm": "clip",
            "budget": FULL_TURN_BUDGET,
            "full_turn": True,
            "status": delivery["status"],
            "terminal": delivery["terminal"],
            "generated": delivery["generated"],
            "offer_after": delivery["offer_after"],
            "natural_after": OFFER,
            "wall_ns": delivery["wall_ns"],
            "cpu_ns": delivery["cpu_ns"],
            "decision_ns": delivery["decision_ns"],
            "offer_ns": trial.offer_ns,
            "natural_marker_ns": trial.natural_marker_ns,
            "draft_vocab": CLIP,
            "target_vocab": VOCAB,
            "identity_sha256": ident_sha,
            "trajectory_sha256": pin(mtp_trace),
            "steps_ns": delivery["steps_ns"],
            "checks": guide.checks,
            "preview_retire_calls": trial.preview_retire_calls,
            "retired_at": guide.retired_at,
            "retire_reason": guide.retire_reason,
            "paired_calls": paired_calls,
        }
        counts = full_turn_measured(mtp_row, budget=FULL_TURN_BUDGET)
        require(counts["post_natural_attempts"] > 0 and counts["last_check_after"] >= OFFER, "mtp_post_offer")
        mtp_row["counts"] = counts
        if is_audit:
            mtp_row["shadow"] = guide.target.proof
            mtp_row["common"] = agreement(guide.draft.counterfactual, guide.checks, trial.observed)
            verify_shadow(mtp_row["shadow"], counts)
            common({"arm": "clip", "common": mtp_row["common"]}, counts)
        clip_streams.request = None
        guide.boundary = None
        current_trace["mtp"] = mtp_row
        return trial, prompt, _assemble(trial.queue)

    start, cpu = perf_counter_ns(), process_time_ns()
    voice_cls = clause_voice(OnsetKokoro, meter, trace) if is_clause else routed_voice(OnsetKokoro, meter, trace)
    voice = voice_cls(cpu_bundle=BUILD, cpu_threads=1)
    voice.model_path = seal.CONTROL / "kokoro.onnx"
    with OnsetSession(agent.generator, agent.vocab, voice) as session:
        session.agent = agent
        try:
            session.warm()
        finally:
            trace["warm_ops"] = meter.read()
            trace["voice_warm_ns"] = perf_counter_ns() - start
            trace["voice_cpu_ns"] = process_time_ns() - cpu
        check_route("tiles", -1, trace["warm_scope"], trace["warm_ops"])
        handle = tiles.inspect_engine(voice)
        gc.collect()
        if baseline_mem is None:
            baseline_mem = paced.checkpoint(trace["memory"], "before_turn", mx=mx)
        with (
            bind(paced, "measure", measure_turn),
            bind(paced, "verify_delivery", verify_clause_delivery if is_clause else orig_verify),
            bind(paced, "timings", clause_timings if is_clause else orig_timings),
        ):
            row = lane.turn(session, streams, payload, trace, contract, folder, admitted_ns, previous_trace)
        expected_released = native_count + (0 if is_clause else 1)
        require(
            native_streams.released == expected_released
            and row["words_sha256"] == contract.control["words_sha256"],
            "turn_identity",
        )
        jobs = trace["jobs"]
        if is_clause:
            require(row["offer_after"] == trace["selection"]["prefix_after"], "clause_offer_identity")
            segments = trace["delivery"]["audio"]["segments"]
            require(
                len(jobs) == len(segments) == 5
                and all(
                    job["finished"] and not job["aborted"] and job["calls"] == 1 and job["frames"] == seg["frames"]
                    for job, seg in zip(jobs, segments, strict=True)
                ),
                "clause_jobs",
            )
            for slot, job in enumerate(jobs):
                require(encoded(job["scope"]) == encoded([int(slot == 0), 48, 48]), "clause_scope")
                ops = seal.operations(job["ops"], 48 if slot == 0 else 0)
                if slot == 0:
                    require(ops["ns"]["helper_cpu"] > 0 and ops["counts"]["helpers"] > 0, "clause_tiled_helper")
                    trace["clause_dimensions_sha256"] = ops["dimensions_sha256"]
        else:
            require(row["offer_after"] == contract.control["offer_after"], "native_offer_identity")
            require(
                len(jobs) == len(contract.segments)
                and all(
                    job["finished"] and not job["aborted"] and job["calls"] == 1 and job["frames"] == segment["frames"]
                    for job, segment in zip(jobs, contract.segments, strict=True)
                ),
                "native_jobs",
            )
            for slot, job in enumerate(jobs):
                ops = check_route("tiles", slot, job["scope"], job["ops"])
                if slot == 0:
                    require(ops["dimensions_sha256"] == contract.dimensions, "preview_operators")
        trace["disposal_begin_ns"] = perf_counter_ns() - admitted_ns
    del voice, session
    gc.collect()
    trace["disposed"] = handle() is None
    require(trace["disposed"] and not meter.read(), "voice_release")
    trace["disposal_end_ns"] = perf_counter_ns() - admitted_ns
    active = paced.checkpoint(trace["memory"], "after_turn", mx=mx)
    trace["retained_mlx_delta_bytes"] = active - baseline_mem
    require(trace["retained_mlx_delta_bytes"] <= CACHE_LIMIT_BYTES, "retained_activations")
    return row, baseline_mem, expected_released


def run_panel(report, start):
    require(
        sys.platform == "darwin"
        and os.environ.get("MLX_ENABLE_TF32") == "0"
        and "mlx" not in sys.modules,
        "darwin_run_environment",
    )
    sys.path[:0] = [
        str(ROOT / name)
        for name in ("src", "scripts", "out/e2v_study/lib", "out/encoder_v6/lib", "out/encoder_v6/apple_inference/lib")
    ]
    from scripts import decode_d42 as d42
    from scripts import decode_d45_stage as stage
    from scripts import decode_d47 as paced
    from scripts.decode_d56.native import Meter
    from scripts.decode_d58.draft import Weights
    from scripts.decode_d58.integrity import check_weights
    from scripts.decode_d58.policy import CLIP, VOCAB
    from scripts.decode_d58.primitive import Twin, hardware
    from scripts.local_gpu import acquire_gpu
    from scripts.reasoning_audio_repair import slim_weights
    from scripts.reasoning_audio_repair.slim_pilot import bind
    from scripts.v6_sentence_preview_record import voice_runtime

    spec = protocol()
    path = ROOT / spec["input"]["file"]
    require(path.resolve(strict=True) == path, "input_path")
    out = OUTPUT / "run"
    replies_dir = out / "replies"
    audit_dir = out / "audit_replies"
    replies_dir.mkdir(mode=0o700, exist_ok=False)
    audit_dir.mkdir(mode=0o700, exist_ok=False)

    serving = {"runs": [], "memory": {}}
    materialize = slim_weights.mlx_text
    retained = {}
    mtp_meta = {"clip_vocab": CLIP, "target_vocab": VOCAB, "budget": FULL_TURN_BUDGET, "full_turn": True}

    def keep(mx, tensors, weights, predicate):
        text = materialize(mx, tensors, weights, predicate)
        t0, c0 = perf_counter_ns(), process_time_ns()
        require(not retained and "retain_ns" not in mtp_meta, "second_load")
        retained.update((k, v) for k, v in text.items() if k.startswith("mtp."))
        mtp_meta.update(
            retained_payload_bytes=check_weights(retained, mx.float16),
            retain_ns=perf_counter_ns() - t0,
            retain_cpu_ns=process_time_ns() - c0,
        )
        return text

    def serve(agent, streams, payload, contract, folder, model, admitted_ns):
        import mlx.core as mx

        require(model is serving and retained, "missing_mtp_weights")
        voice_runtime()
        require(stage.verify_voice() == contract.runtime, "voice_runtime")
        native_streams = agent.generator
        owner = native_streams.generator
        require(owner._mx is mx and hardware(mx) == "Apple M5", "apple_m5_required")

        t0, c0 = perf_counter_ns(), process_time_ns()
        weights = Weights(owner, retained)
        retained.clear()
        engine = Twin(mx)
        mx.synchronize()
        mx.clear_cache()
        mtp_meta.update(
            pack_ns=perf_counter_ns() - t0,
            pack_cpu_ns=process_time_ns() - c0,
            mtp_bytes=weights.bytes,
            before=d42.memory(mx),
        )
        meter = Meter(contract.candidate)
        baseline_mem = None
        native_count = 0
        try:
            audit_trace = {
                "index": 0,
                "mode": "preview",
                "arm": "worker",
                "variant": "clause",
                "d63_arm": "tiles_clip_clause",
                "audit": True,
                "cycle_start_ns": perf_counter_ns() - admitted_ns,
                "memory": {},
                "jobs": [],
            }
            audit_cpu = process_time_ns()
            audit_row, baseline_mem, native_count = _cycle(
                agent,
                native_streams,
                owner,
                weights,
                engine,
                streams,
                payload,
                contract,
                audit_dir,
                admitted_ns,
                meter,
                audit_trace,
                baseline_mem,
                None,
                is_clause=True,
                is_audit=True,
                native_count=native_count,
            )
            audit_trace["cycle_cpu_ns"] = process_time_ns() - audit_cpu
            audit_trace["cycle_end_ns"] = perf_counter_ns() - admitted_ns
            audit_turn = _turn_record(audit_trace, audit_row, is_audit=True, d63_arm="tiles_clip_clause")
            audit_trajectory = audit_turn["mtp"]["trajectory_sha256"]
            audit_selection = audit_turn["selection"]
            audit_render = audit_turn["render_signature_sha256"]
            audit_clause_dims = audit_turn["clause_dimensions_sha256"]
            audit_audio = audit_turn["audio_desc"]

            timed_turns = []
            timed_traces = []
            first_tiles_trace = None
            for idx, d63_arm in enumerate(ORDER):
                is_clause = d63_arm == "tiles_clip_clause"
                trace = {
                    "index": idx,
                    "mode": "preview",
                    "arm": "worker",
                    "variant": "clause" if is_clause else "tiles",
                    "d63_arm": d63_arm,
                    "audit": False,
                    "cycle_start_ns": perf_counter_ns() - admitted_ns,
                    "memory": {},
                    "jobs": [],
                }
                timed_traces.append(trace)
                turn_cpu = process_time_ns()
                previous_for_turn = audit_trace if is_clause else first_tiles_trace
                row, baseline_mem, native_count = _cycle(
                    agent,
                    native_streams,
                    owner,
                    weights,
                    engine,
                    streams,
                    payload,
                    contract,
                    replies_dir,
                    admitted_ns,
                    meter,
                    trace,
                    baseline_mem,
                    previous_for_turn,
                    is_clause=is_clause,
                    is_audit=False,
                    native_count=native_count,
                )
                trace["cycle_cpu_ns"] = process_time_ns() - turn_cpu
                trace["cycle_end_ns"] = perf_counter_ns() - admitted_ns
                record = _turn_record(trace, row, is_audit=False, d63_arm=d63_arm)
                if is_clause:
                    require(
                        record["mtp"]["trajectory_sha256"] == audit_trajectory
                        and encoded(record["selection"]) == encoded(audit_selection)
                        and record["render_signature_sha256"] == audit_render
                        and record["clause_dimensions_sha256"] == audit_clause_dims
                        and encoded(record["audio_desc"]) == encoded(audit_audio),
                        "clause_turn_drift",
                    )
                elif first_tiles_trace is None:
                    first_tiles_trace = trace
                else:
                    require(
                        encoded(record["audio_desc"]) == encoded(first_tiles_trace["audio_desc"]),
                        "tiles_audio_drift",
                    )
                timed_turns.append(record)
            model["audit_trace"] = audit_trace
            model["audit_turn"] = audit_turn
            model["timed_traces"] = timed_traces
            model["timed_turns"] = timed_turns
        finally:
            t1, c1 = perf_counter_ns(), process_time_ns()
            del engine, weights
            gc.collect()
            mx.synchronize()
            mx.clear_cache()
            mtp_meta.update(
                disposal_ns=perf_counter_ns() - t1,
                disposal_cpu_ns=process_time_ns() - c1,
                after=d42.memory(mx),
            )

    with acquire_gpu("D63 live tiles+full_turn_clip+clause"), bind_asr_capacity(ASR_CAPACITY):
        admitted_ns = perf_counter_ns()
        report["preflight_ns"] = admitted_ns - start
        with (
            bind(slim_weights, "mlx_text", keep),
            bind(paced, "registration", authority),
            bind(paced, "serve", serve),
        ):
            paced.run(path, replies_dir, serving, admitted_ns)

    require(not retained and len(serving["timed_turns"]) == len(ORDER), "incomplete_panel")
    from .score import _d56_control_warm, assess

    summary = assess(
        serving["audit_turn"],
        serving["timed_turns"],
        d56_control_ns=_d56_control_warm(),
        expected={
            "token_sha256": spec["authority"]["token_sha256"],
            "signature_sha256": spec["authority"]["signature_sha256"],
            "pcm_sha256": spec["authority"]["pcm_sha256"],
        },
        verify_files=True,
        run_root=out,
    )
    report.update(
        asr_queue_capacity=ASR_CAPACITY,
        mtp_setup=mtp_meta,
        allocator=serving["decode"]["loader"],
        input_read_ns=serving["input_read_ns"],
        listener_setup_ns=serving["listener_setup_ns"],
        language_setup_ns=serving["decode"]["language_setup_ns"],
        audit_turn=serving["audit_turn"],
        timed_turns=serving["timed_turns"],
        summary=summary,
    )


def run_synthetic(report):
    import unittest

    from scripts import decode_d48_lane, decode_d48_metrics

    compiled = []
    for path in sorted((ROOT / SOURCE).glob("*.py")):
        compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
        compiled.append(str(path.relative_to(ROOT)))
    spec = protocol()
    require(spec["asr_queue_capacity"] == ASR_CAPACITY, "synthetic_capacity")
    require(decode_d48_lane.CAPACITY == 4 and decode_d48_metrics.CAPACITY == 4, "frozen_d48_capacity")
    with bind_asr_capacity(ASR_CAPACITY):
        require(
            decode_d48_lane.CAPACITY == ASR_CAPACITY and decode_d48_metrics.CAPACITY == ASR_CAPACITY,
            "bound_capacity",
        )
    require(decode_d48_lane.CAPACITY == 4 and decode_d48_metrics.CAPACITY == 4, "restored_capacity")

    if os.environ.get("D63_SYNTHETIC_SUBTEST") == "1":
        report.update(
            tests=1,
            planned=1,
            failed=[],
            compiled=compiled,
            inference=False,
            asr_capacity_frozen=decode_d48_lane.CAPACITY,
            asr_capacity_target=ASR_CAPACITY,
        )
        return

    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_decode_d63.py")
    count = suite.countTestCases()
    require(count > 0, "missing_d63_tests")
    result = unittest.TextTestRunner(verbosity=2, failfast=True).run(suite)
    report.update(
        tests=result.testsRun,
        planned=count,
        failed=[case.id() for case, _ in result.failures + result.errors],
        compiled=compiled,
        inference=False,
        asr_capacity_frozen=decode_d48_lane.CAPACITY,
        asr_capacity_target=ASR_CAPACITY,
    )
    require(result.wasSuccessful() and not result.skipped and result.testsRun == count, "synthetic_cases")


def execute_stage(report, launch, start, *, output_root):
    stage = report["phase"]
    previous, history = preceding(stage, launch["plan"], output_root=output_root)
    require(previous == launch["previous"], "receipt_chain")
    if stage == "synthetic":
        run_synthetic(report)
        require(not {"torch", "mlx", "mlx.core"}.intersection(sys.modules), "synthetic_runtime")
    elif stage == "run":
        require(launch["preflight_ns"] > 0, "missing_preflight")
        run_panel(report, start)
    elif stage == "score":
        from .score import collect

        collect(history, report, write_result=True, output_root=output_root)
    elif stage == "verify":
        from .score import collect

        collect(history, report, write_result=False, output_root=output_root)


def main(stage):
    portable = os.environ.get("D63_PORTABLE") == "1"
    require(
        stage in STAGES
        and Path.cwd().resolve() == ROOT
        and os.getpid() == os.getpgrp()
        and os.environ.get("D63_PARENT") == str(os.getppid())
        and os.environ.get("MLX_ENABLE_TF32") == "0"
        and "mlx" not in sys.modules
        and os.environ.get("HF_HUB_OFFLINE") == os.environ.get("TRANSFORMERS_OFFLINE") == "1",
        "guarded_worker",
    )
    if not portable:
        require(sys.platform == "darwin", "darwin_worker")
    base = Path(os.environ.get("D63_OUTPUT", str(OUTPUT))).resolve()
    root = base / stage
    path = root / "admission.json"
    launch = read(path)
    cap, bound = protocol()["limits"][stage]
    require(
        launch["mode"] == stage
        and launch["pid"] == os.getppid()
        and launch["study"] == "D63"
        and launch["limit"] == cap
        and launch["deadline"] == bound
        and launch["status"] == "admitted"
        and admitted(launch, True, cap, launch["after"], launch["swap_after"])
        and set(root.iterdir()) == {path},
        "admission",
    )
    start = perf_counter_ns()
    report = {
        "study": "D63",
        "phase": stage,
        "protocol_sha256": protocol_sha256(),
        "plan_sha256": launch["plan"],
        "admission": checkpoint(path),
        "grant_to_worker_ns": start - launch["grant_ns"],
        "status": "stopped",
    }

    def stop(signum, frame):
        raise InterruptedError("guard_signal")

    signal.signal(signal.SIGTERM, stop)
    sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]
    try:
        require(registration() == launch["plan"], "plan")
        execute_stage(report, launch, start, output_root=base)
        require(
            registration() == launch["plan"] == report["plan_sha256"] and checkpoint(path) == report["admission"],
            "changed_plan",
        )
        report["status"] = "complete"
    except (
        Rejected,
        OSError,
        ValueError,
        RuntimeError,
        LookupError,
        TypeError,
        AssertionError,
        ArithmeticError,
        KeyboardInterrupt,
        SystemExit,
    ) as exc:
        report.update(error=type(exc).__name__, failure_lines=[])
        tb = exc.__traceback__
        while tb:
            report["failure_lines"].append([Path(tb.tb_frame.f_code.co_filename).name, tb.tb_lineno])
            tb = tb.tb_next
        raise SystemExit(1) from None
    finally:
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        self_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        child_rss = children.ru_maxrss
        if sys.platform != "darwin":
            self_rss *= 1024
            child_rss *= 1024
        report.update(
            wall_ns=perf_counter_ns() - start,
            process_cpu_ns=process_time_ns(),
            children_cpu_ns=round((children.ru_utime + children.ru_stime) * 1e9),
            peak_child_rss_bytes=child_rss,
            peak_rss_bytes=self_rss,
        )
        if sys.platform == "darwin" and not portable:
            from guard_spoken_reasoning import usage

            footprint = usage(os.getpid())
            report["peak_physical_bytes"] = max(footprint.physical_bytes, footprint.peak_physical_bytes)
            if max(report["peak_physical_bytes"], self_rss + child_rss) > cap * 2**20:
                report.update(status="stopped", error="peak")
        elif self_rss + child_rss > cap * 2**20:
            report.update(status="stopped", error="peak")
        save(root / "receipt.json", report)
    require(report["status"] == "complete", "worker_stopped")


if __name__ == "__main__":
    main(*sys.argv[1:])
