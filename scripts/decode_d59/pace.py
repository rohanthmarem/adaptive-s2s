from __future__ import annotations

import gc
import os
import sys
from time import perf_counter_ns, process_time_ns

from scripts import decode_d45_results as audit
from scripts import decode_d47 as paced
from scripts import decode_d48 as lane
from scripts import decode_d49 as tiles
from scripts import decode_d49_seal as seal
from scripts.decode_d56 import audit as frozen
from scripts.decode_d56 import pace as stock
from scripts.decode_d56.clocks import graph_cost, measured
from scripts.decode_d56.native import Meter
from scripts.reasoning_audio_repair.common import encoded, pin, require

from . import reference
from .audio import describe
from .contract import ORDER, OUTPUT, ROOT, prior, protocol, read, registration
from .metrics import screen


def authority():
    contract = frozen.authority()
    design = protocol()
    require(contract.plan == design["prior"][str(prior.PLAN)]
            and contract.native == design["prior"][str(prior.NATIVE)], "native_pin")
    anchor = read(prior.RESULT)
    audit.match(anchor, public_inputs=1, signature_sha256=contract.signature, candidate_sha256=contract.candidate,
                pcm_sha256=contract.baseline["pcm_sha256"], samples=436896, order=list(prior.ORDER))
    contract.plan = registration()
    return contract


def clause_voice(base, meter, trace):
    class Voice(tiles.measured_voice(base, meter, trace)):
        def synthesize(self, *args, **kwargs):
            jobs = trace["jobs"]
            if jobs:
                target, key = jobs[-1], "scope"
                require(len(jobs) <= 5 and not target["finished"]
                        and (not target["preview"] or len(jobs) == 1), "private_route")
            else:
                target, key = trace, "warm_scope"
            require(key not in target, "duplicate_route")
            meter.begin(bool(jobs) and target["preview"])
            try:
                return super().synthesize(*args, **kwargs)
            finally:
                target[key] = meter.end()

    return Voice


def verify_clause(trace, trial, prompt, pcm, contract, proof):
    from scripts.decode_d45_delivery import accepted

    row, cue = trace["delivery"], trace["cue"]
    audit.match(cue, tick_source="stream")
    decoder = trial.native.copy()
    decoder.update(accepted(prompt, cue["code"], trial.observed, trial.text, decoder, contract.baseline))
    trace["decoder"] = decoder
    language = reference.language_signature(trace, contract)
    note = trace["selection"] = reference.proposal(trial.choice, language)
    trace["natural_marker_ns"] = trial.natural_marker_ns
    if note["route"] != "clause":
        audit.segments(row["audio"], pcm, language)
        raise ValueError("unexpected_natural_fallback")
    require(encoded(note) == encoded(proof["selection"]) and trial.turn.count == len(trial.works) == 5,
            "selection_drift")
    signature = reference.render_signature(language, note, proof["reference"])
    audit.preview.check_trial(row | {"row": trace["index"]}, (trace["index"], cue["code"], "preview"))
    audit.match(row, status="accepted", native_status="candidate", terminal="stop", offer_after=note["prefix_after"],
                prompt=signature["prompt_sha256"], tokens=signature["token_sha256"],
                text=signature["text_sha256"], generated=signature["generated_count"])
    audit.segments(row["audio"], pcm, signature)
    require(encoded(describe(pcm, row["audio"]["segments"])) == encoded(proof["reference"]["audio"]),
            "oracle_disagreement")
    trace["signature_sha256"] = pin(signature)
    return signature


def measure_clause(session, transcript, trace, origin):
    from inkling_duplex.sentence_preview import _assemble
    from scripts.v6_attention_reply import hard_cue

    from .dispatch import ClauseRequest, Delivery

    require(trace["asr_closed"] is True, "recognizer_open")
    code = hard_cue("audio", trace["cue"]["code"])
    agent = session.agent
    prompt = agent.render(system_prompt=agent.system, history=[], user_text=transcript.strip(), num_audio_tokens=0)
    require(1 <= len(prompt) <= 224, "prompt_length")
    trial = ClauseRequest(session, trace["mode"], Delivery())
    try:
        row = trace["delivery"] = trial.run(prompt, code)
        trace["request_ns"] = trial.start - origin
        require(row["status"] == "accepted", "native_refusal")
        return trial, prompt, _assemble(trial.queue)
    except BaseException:
        if trial.choice is not None:
            trace["selection"] = trial.note()
        raise


def clause_turn(session, streams, payload, trace, contract, folder, admitted, proof):
    from scripts.reasoning_audio_repair.slim_pilot import bind

    timing = paced.timings

    def verify(*args):
        return verify_clause(*args, proof=proof)

    def measured_delivery(record, signature):
        return timing(reference.delivery_view(record, signature), signature)

    with (
        bind(paced, "measure", measure_clause),
        bind(paced, "verify_delivery", verify),
        bind(paced, "timings", measured_delivery),
    ):
        return lane.turn(session, streams, payload, trace, contract, folder, admitted, None)


def clause_cycle(agent, streams, payload, contract, folder, report, admitted, meter, trace, baseline, proof):
    from inkling_duplex.sentence_preview import OnsetKokoro, OnsetSession
    from scripts import v6_call as calls
    from scripts.reasoning_audio_repair.slim_pilot import bind

    require(calls.KOKORO.resolve() == seal.CONTROL and not meter.read() and baseline is not None, "voice_start")
    trace["library_sha256"] = seal.binary(prior.BUILD / seal.LIBRARY)
    require(trace["library_sha256"] == contract.candidate, "changed_library")
    start, cpu = perf_counter_ns(), process_time_ns()
    voice = clause_voice(OnsetKokoro, meter, trace)(cpu_bundle=prior.BUILD, cpu_threads=1)
    voice.model_path = seal.CONTROL / "kokoro.onnx"
    with OnsetSession(agent.generator, agent.vocab, voice) as session:
        session.agent = agent
        try:
            session.warm()
        finally:
            trace["warm_ops"] = meter.read()
            trace["voice_warm_ns"] = perf_counter_ns() - start
            trace["voice_cpu_ns"] = process_time_ns() - cpu
        stock.check_route("tiles", -1, trace["warm_scope"], trace["warm_ops"])
        handle = tiles.inspect_engine(voice)
        gc.collect()
        trace["graph"] = []
        with bind(agent, "generator", measured(agent.generator, trace["graph"])):
            row = clause_turn(session, streams, payload, trace, contract, folder, admitted, proof)
        origin = admitted + trace["admitted_to_capture_ns"] + trace["request_ns"]
        for mark in trace["graph"]:
            mark[1:] = [stamp - origin for stamp in mark[1:]]
        graph_cost(trace["graph"], trace["delivery"]["steps_ns"], trace["natural_marker_ns"])
        report["observations"].append(row)
        trace["released_streams"] = agent.generator.released
        require(trace["released_streams"] == trace["index"] + 1 and row["words_sha256"] == contract.control["words_sha256"]
                and row["offer_after"] == proof["selection"]["prefix_after"], "clause_identity")
        jobs = trace["jobs"]
        require(len(jobs) == 5 and all(
            job["finished"] and not job["aborted"] and job["calls"] == 1 and job["frames"] == part["frames"]
            for job, part in zip(jobs, proof["reference"]["parts"], strict=True)
        ), "private_jobs")
        for index, job in enumerate(jobs):
            require(job["scope"] == [int(index == 0), 48, 48], "route_count")
            seal.operations(job["ops"], 48 if index == 0 else 0)
        trace["disposal_begin_ns"] = perf_counter_ns() - admitted
    return handle, baseline


def serve(agent, streams, payload, contract, folder, report, admitted, proof):
    import mlx.core as mx

    from scripts import decode_d45_stage as stage
    from scripts.reasoning_audio_repair.slim_pilot import bind
    from scripts.v6_sentence_preview_record import voice_runtime

    from .dispatch import inspect_prefix

    voice_runtime()
    require(stage.verify_voice() == contract.runtime, "voice_runtime")
    meter = Meter(contract.candidate)
    report.update(native_sha256=contract.native, candidate_sha256=contract.candidate, observations=[])
    original = paced.verify_delivery
    first = {}

    def boundary(trace, trial, prompt, pcm, contract):
        signature = original(trace, trial, prompt, pcm, contract)
        choice = inspect_prefix(agent.vocab, trial.observed, trial.text)
        report["selection"] = reference.proposal(choice, signature)
        first.update(pieces=choice.pieces, stock=describe(pcm, trace["delivery"]["audio"]["segments"]))
        return signature

    baseline = None
    for i, variant in enumerate(ORDER if proof is not None else ORDER[:1]):
        trace = dict(index=i, mode="preview", arm="worker", variant=variant,
                     cycle_start_ns=perf_counter_ns() - admitted, memory={}, jobs=[])
        report["runs"].append(trace)
        cpu = process_time_ns()
        args = agent, streams, payload, contract, folder, report, admitted, meter, trace, baseline
        if proof is None:
            with bind(paced, "verify_delivery", boundary):
                handle, baseline = stock.cycle(*args)
        elif variant == "clause":
            handle, baseline = clause_cycle(*args, proof)
        else:
            handle, baseline = stock.cycle(*args)
        gc.collect()
        trace["disposed"] = handle() is None
        require(trace["disposed"] and not meter.read(), "voice_release")
        trace["disposal_end_ns"] = perf_counter_ns() - admitted
        active = paced.checkpoint(trace["memory"], "after_turn", mx=mx)
        trace["retained_mlx_delta_bytes"] = active - baseline
        require(active <= baseline + paced.d42.CACHE_BYTES, "retained_activations")
        trace["cycle_cpu_ns"] = process_time_ns() - cpu
        trace["cycle_end_ns"] = perf_counter_ns() - admitted
    report["signature_sha256"] = contract.signature
    report["first_admitted_to_ready_ns"] = (
        report["runs"][0]["admitted_to_capture_ns"] + report["observations"][0]["ns"]["capture_to_ready"]
    )
    if proof is None:
        report["upper"] = screen(report["selection"], read(prior.RESULT), protocol())
        if report["upper"]["passed"]:
            report["reference"] = reference.render(first["pieces"], folder)
        report.update(reference.decide(report, first["stock"], report.get("reference")))
        reference.check(report, contract)


def run(report, start, history):
    require(paced.registration is lane.prior_contract and prior.ORDER == seal.ORDER, "changed_harness")
    require(os.environ.get("MLX_ENABLE_TF32") == "0" and "mlx" not in sys.modules, "fresh_precision")
    sys.path[:0] = [str(ROOT / name) for name in (
        "src", "scripts", "out/e2v_study/lib", "out/encoder_v6/lib", "out/encoder_v6/apple_inference/lib",
    )]
    from guard_spoken_reasoning import environment, preflight
    from scripts.local_gpu import acquire_gpu
    from scripts.reasoning_audio_repair.slim_pilot import bind

    path = ROOT / protocol()["input"]["file"]
    require(path.resolve(strict=True) == path, "exposed_input")
    stage = report["phase"]
    report.update(memory={}, runs=[], playback=False, external_guard_required=True, promotion=False,
                  live_latency_claim=False, quality_claim=False, d48_sha256=seal.PRIOR_SHA)
    proof = history["screen"][0] if stage == "pace" else None

    def resident(*args):
        serve(*args, proof)

    preflight()
    os.environ.update(environment())
    with acquire_gpu("D59 private clause " + stage):
        if proof is not None:
            require(proof["pace_allowed"] is True and reference.check(proof, authority()) is not None,
                    "ineligible_pilot")
        admitted = perf_counter_ns()
        report["preflight_ns"] = admitted - start
        folder = OUTPUT / stage / "replies"
        folder.mkdir(mode=0o700)
        with bind(paced, "registration", authority), bind(paced, "serve", resident):
            paced.run(path, folder, report, admitted)
