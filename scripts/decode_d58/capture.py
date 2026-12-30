from __future__ import annotations

import gc
from time import perf_counter_ns, process_time_ns

from scripts.reasoning_audio_repair.common import ROOT, encoded, pin, require

from .contract import OUTPUT, baseline, prior, protocol
from .integrity import check_weights
from .screen import screen


def capture(agent, streams, payload, contract, folder, report, admitted):
    import mlx.core as mx

    from scripts import decode_d45_stage as stage
    from scripts import decode_d47 as paced
    from scripts import decode_d48_results
    from scripts.decode_d56 import audit, pace
    from scripts.reasoning_audio_repair.slim_pilot import bind
    from scripts.v6_attention_reply import hard_cue
    from scripts.v6_sentence_preview_record import voice_runtime

    voice_runtime()
    require(stage.verify_voice() == contract.runtime and not report["runs"], "capture_runtime")
    measure = paced.measure
    approved = {}

    def record(session, transcript, trace, origin):
        require(trace["asr_closed"] is True and not approved, "duplicate_or_open_asr")
        trial, prompt, pcm = measure(session, transcript, trace, origin)
        approved.update(prompt=tuple(int(t) for t in prompt), code=hard_cue("audio", trace["cue"]["code"]))
        return trial, prompt, pcm

    meter = pace.Meter(contract.candidate)
    trace = dict(index=0, mode="preview", arm="worker", variant="control", cycle_start_ns=perf_counter_ns() - admitted,
                 memory={}, jobs=[])
    report["runs"].append(trace)
    cpu = process_time_ns()
    with bind(paced, "measure", record):
        handle, initial = pace.cycle(agent, streams, payload, contract, folder, report, admitted, meter, trace, None)
    gc.collect()
    trace["disposed"] = handle() is None
    require(trace["disposed"] and not meter.read(), "capture_disposal")
    trace["disposal_end_ns"] = perf_counter_ns() - admitted
    active = paced.checkpoint(trace["memory"], "after_turn", mx=mx)
    trace["retained_mlx_delta_bytes"] = active - initial
    trace["cycle_cpu_ns"] = process_time_ns() - cpu
    trace["cycle_end_ns"] = perf_counter_ns() - admitted
    row, checked = decode_d48_results.turn(trace, contract, folder / "0-preview.wav", initial)
    require(encoded(row) == encoded(report["observations"][0]) and checked["audio"]["segments"] == contract.segments
            and trace["signature_sha256"] == contract.signature and trace["released_streams"] == 1, "capture_identity")
    audit.voice(trace, row, contract)
    fields = ("prompt_sha256", "prompt_tokens", "code", "token_sha256", "generated_count", "text_sha256",
              "sentence_sha256", "eligible", "repeated_trigrams")
    return approved, dict(
        identity_sha256=pin({key: trace["decoder"][key] for key in fields}),
        signature_sha256=trace["signature_sha256"], pcm_sha256=checked["audio"]["pcm_sha256"],
        samples=checked["audio"]["samples"], wave_sha256=trace["wave_sha256"], asr_closed=trace["asr_closed"],
        offer_after=row["offer_after"], jobs=len(trace["jobs"]), variant=trace["variant"], mode=trace["mode"],
        arm=trace["arm"], released_streams=trace["released_streams"],
        cycle_ns=trace["cycle_end_ns"] - trace["cycle_start_ns"],
        cycle_cpu_ns=trace["cycle_cpu_ns"], disposed=trace["disposed"], retained_bytes=active - initial,
    )


def run(report):
    from scripts import decode_d47 as paced
    from scripts import decode_d48 as lane
    from scripts.decode_d56.audit import authority
    from scripts.reasoning_audio_repair import slim_weights
    from scripts.reasoning_audio_repair.slim_pilot import bind

    require(paced.registration is lane.prior_contract, "changed_harness")
    prior_result = baseline()
    require(slim_weights.PLAN["decoder"]["revision"] == protocol()["authority"]["revision"], "revision")
    path = ROOT / prior.protocol()["input"]["file"]
    require(path.resolve(strict=True) == path, "capture_source")
    folder = OUTPUT / "screen" / "replies"
    folder.mkdir(mode=0o700, exist_ok=False)
    serving = dict(runs=[], observations=[], memory={})
    materialize = slim_weights.mlx_text
    retained = {}

    def keep(mx, tensors, weights, predicate):
        text = materialize(mx, tensors, weights, predicate)
        start, cpu = perf_counter_ns(), process_time_ns()
        require(not retained and "retain_ns" not in report, "second_load")
        retained.update((k, v) for k, v in text.items() if k.startswith("mtp."))
        report.update(retained_payload_bytes=check_weights(retained, mx.float16),
                      retain_ns=perf_counter_ns() - start, retain_cpu_ns=process_time_ns() - cpu)
        return text

    def serve(agent, streams, payload, contract, out, model, admitted):
        require(model is serving and retained and contract.signature == prior_result["signature_sha256"],
                "unsealed_capture")
        inputs, receipt = capture(agent, streams, payload, contract, out, model, admitted)
        report["capture"] = receipt
        require(receipt["pcm_sha256"] == prior_result["pcm_sha256"] and receipt["samples"] == prior_result["samples"],
                "changed_speech")
        report["experiment"] = {}
        report["projection"] = screen(
            agent, retained, inputs["prompt"], inputs["code"], agent.stops,
            expected=contract.baseline, capture_identity=receipt["identity_sha256"], evidence=report["experiment"],
        )

    with bind(slim_weights, "mlx_text", keep), bind(paced, "registration", authority), bind(paced, "serve", serve):
        paced.run(path, folder, serving, perf_counter_ns())
    require(not retained and len(serving["runs"]) == 1 and serving["plan_sha256"] == prior_result["plan_sha256"],
            "capture_scope")
    proof = serving["decode"]["loader"]
    report.update(allocator=proof, input_read_ns=serving["input_read_ns"],
                  listener_setup_ns=serving["listener_setup_ns"], language_setup_ns=serving["decode"]["language_setup_ns"],
                  checkpoint_sha256=proof["comparison"]["checkpoint"])
