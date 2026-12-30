from __future__ import annotations

import argparse
import gc
import os
import resource
import signal
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from types import SimpleNamespace

from scripts import decode_d42 as d42
from scripts import decode_d45 as d45
from scripts import decode_d46 as d46
from scripts.reasoning_audio_repair.common import ROOT, encoded, pin, require, sha, write_once


PLAN = Path("experiments/decode/d47/plan.json")
OUTPUT = ROOT / "out/decode/d47"
CAP_BYTES = 6144 * 1024**2
PAIRS = ((1, 2, 3), (6, 5, 4))


class FreshStreams:
    def __init__(self, generator):
        self.generator = generator
        self.released = 0

    @contextmanager
    def stream(self, prompt, code, stops, cap):
        stream = self.generator.stream(prompt, code, stops, cap)
        lease = stream._generator
        try:
            with stream:
                cache = stream._cache
                require(not stream.closed and len(cache) == 24 and stream._index == 0, "language_cache_start")
                yield stream
            require(stream.closed and not cache and stream._generator is None and stream._input is None,
                    "language_cache_end")
        finally:
            lease.close()
        require(lease._cache is None and lease._decoder is None, "retained_lease")
        self.generator.invalidate()
        self.released += 1


def registration():
    from scripts import decode_d45_results as audit

    raw = audit.read(PLAN)
    require(raw == subprocess.check_output(["git", "show", "HEAD:" + str(PLAN)], stdin=subprocess.DEVNULL),
            "uncommitted_registration")
    spec = audit.parse(raw)
    audit.match(spec, study="D47", order=list(d45.ORDER), pairs=[list(p) for p in PAIRS],
                input_pcm_sha256=d42.SMOKE, playback=False, max_combined_mib=CAP_BYTES // 1024**2)
    for name, digest in spec["sources"].items():
        require(sha(audit.read(Path(name))) == digest, "changed_source")
    serial, sealed, baseline, runtime, authority = audit.registration()
    early, cast = (audit.parse(audit.read(plan.with_name("result.json"))) for plan in (d45.PLAN, d46.PLAN))
    for row, study, plan in ((early, "D45", serial), (cast, "D46", sealed)):
        audit.match(row, study=study, plan_sha256=plan, matched=True, public_inputs=1,
                    verifier_sha256=sha(audit.read(Path(audit.__file__))),
                    signature_sha256=spec["signature_sha256"], pcm_sha256=baseline["pcm_sha256"],
                    sample_rate=baseline["rate"], samples=baseline["samples"])
    audit.match(cast, d45_sha256=early["runs"]["stream"]["receipt_sha256"])
    return SimpleNamespace(plan=sha(raw), baseline=baseline, runtime=runtime, authority=authority,
                           signature=spec["signature_sha256"], table=cast["digest_table_sha256"],
                           table_bytes=cast["digest_table_bytes"], anchor=cast["runs"]["a1"]["receipt_sha256"])


def table(contract):
    from scripts import decode_d45_results as audit

    raw = d46.receipt(d46.OUTPUT / "a1/model.json", contract.anchor, d46.OUTPUT)
    digests = audit.parse(raw)["stages"]["decode"]["digests"]
    require(type(digests) is list and len(digests) == 335 and pin(digests) == contract.table
            and len(encoded(digests)) == contract.table_bytes, "sealed_table")
    return digests


def input_bytes(path):
    import numpy as np
    import soundfile as sf

    from scripts.decode_d47_clock import RATE, SAMPLES

    require(path.is_file() and path.stat().st_size <= 2**21, "input_path")
    with sf.SoundFile(path) as wav:
        require((wav.format, wav.subtype, wav.samplerate, wav.channels, len(wav))
                == ("WAV", "FLOAT", RATE, 1, SAMPLES), "input_format")
        pcm = wav.read(dtype="float32")
    require(np.isfinite(pcm).all() and np.max(np.abs(pcm)) >= 1e-5 and sha(pcm) == d42.SMOKE, "input_pcm")
    return pcm.tobytes()


def checkpoint(log, name, *, mx=None):
    from guard_spoken_reasoning import pressure, usage

    memory = usage(os.getpid())
    point = log[name] = {
        "pressure": pressure(), "rss": memory.resident_bytes, "physical": memory.physical_bytes,
        "peak_physical": memory.peak_physical_bytes, "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    require(point["pressure"] == 1 and min(point.values()) > 0 and max(point.values()) <= CAP_BYTES, "host_guard")
    if mx is not None:
        mx.synchronize()
        point["mlx"] = d42.memory(mx)
        mx.clear_cache()
        point["cleared"] = d42.memory(mx)
        require(point["cleared"]["cache_bytes"] == 0, "cache_clear")
        return point["cleared"]["active_bytes"]


def measure(session, transcript, trace, origin):
    from inkling_duplex.sentence_preview import Revocation, _Request, _assemble
    from scripts.v6_attention_reply import hard_cue

    require(trace["asr_closed"] is True, "recognizer_open")
    code = hard_cue("audio", trace["cue"]["code"])
    agent = session.agent
    prompt = agent.render(system_prompt=agent.system, history=[], user_text=transcript.strip(), num_audio_tokens=0)
    require(1 <= len(prompt) <= 224, "prompt_length")
    trial = _Request(session, trace["mode"], Revocation())
    row = trace["delivery"] = trial.run(prompt, code)
    trace["request_ns"] = trial.start - origin
    require(row["status"] == "accepted", "native_refusal")
    return trial, prompt, _assemble(trial.queue)


def verify_delivery(trace, trial, prompt, pcm, contract):
    from scripts import decode_d45_results as audit
    from scripts.decode_d45_delivery import accepted

    row, cue = trace["delivery"], trace["cue"]
    audit.match(cue, tick_source="stream")
    code, mode = cue["code"], trace["mode"]
    audit.preview.check_trial(row | {"row": trace["index"]}, (trace["index"], code, mode))
    decoder = trial.native.copy()
    decoder.update(accepted(prompt, code, trial.observed, trial.text, decoder, contract.baseline))
    trace["decoder"] = decoder
    signature = {k: cue[k] for k in ("input_samples", "input_pcm_sha256", "asr_sha256", "speech_sha256")}
    signature.update({k: decoder[k] for k in d45.REQUEST + d45.IDENTITY if k not in signature})
    signature.update(samples=len(pcm), rate=audit.RATE, pcm_sha256=sha(pcm))
    trace["signature_sha256"] = pin(signature)
    require(trace["signature_sha256"] == contract.signature, "unapproved_response")
    d45.exact(signature, contract.baseline, d45.REQUEST + d45.AUDIO)
    audit.match(row, status="accepted", native_status=signature["status"], terminal="stop",
                prompt=signature["prompt_sha256"], tokens=signature["token_sha256"],
                text=signature["text_sha256"], generated=signature["generated_count"])
    require(signature["eligible"] is True and (row["offer_after"] is not None) == (mode == "preview")
            and len(row["work"]) == (1 if mode == "whole" else len(signature["sentence_sha256"])),
            "route_mismatch")
    audit.segments(row["audio"], pcm, signature)
    return signature


def save_wave(folder, trace, signature, pcm):
    import soundfile as sf

    from scripts import decode_d45_results as audit

    name = f"{trace['index']}-{trace['mode']}.wav"
    with (folder / name).open("x+b") as stream:
        sf.write(stream, pcm, audit.RATE, format="WAV", subtype="FLOAT")
    raw = audit.read(folder / name, cap=2**21)
    readback = audit.audio(raw, signature)
    require(readback.tobytes() == pcm.tobytes(), "wav_changed")
    audit.segments(trace["delivery"]["audio"], readback, signature)
    trace["wave_sha256"] = sha(raw)


def timings(trace, signature):
    from scripts import decode_d45_results as audit
    from scripts.decode_d47_clock import ARRIVALS, pacing

    row = trace["delivery"]
    active = audit.request(trace["decoder"], signature, row["decision_ns"])
    audio, work = row["audio"], row["work"]
    offset = trace["request_ns"]
    require(trace["asr_closed"] is True and trace["closed_ns"] <= offset
            and 0 <= trace["asr_setup_ns"] + trace["asr_begin_ns"] <= trace["setup_to_capture_ns"]
            and row["first_id_ns"] <= active["first_token"], "request_order")
    ready = offset + audio["first_nonzero_ready_ns"]
    end = ARRIVALS[-1]
    dispatch = pacing(trace)
    return {
        "mode": trace["mode"], "index": trace["index"], "offer_after": row["offer_after"],
        "over_80ms": dispatch["over_80ms"], "late_starts_over_80ms": dispatch["late_starts_over_80ms"],
        "max_queued_behind_current": dispatch["max_queued_behind_current"],
        "max_pending_after_push": dispatch["max_pending_after_push"],
        "ns": dispatch["ns"] | active | {
            "turn_cpu": trace["turn_cpu_ns"],
            "asr_setup": trace["asr_setup_ns"], "setup_to_capture": trace["setup_to_capture_ns"],
            "asr_total": trace["asr_setup_ns"] + sum(dispatch["ns"][name] for name in (
                "asr_begin", "asr_push", "asr_finish", "asr_close",
            )),
            "close_to_request": offset - trace["closed_ns"], "request_to_first_id": row["first_id_ns"],
            "request_to_decision": row["decision_ns"], "request_to_ready": audio["first_nonzero_ready_ns"],
            "decision_to_ready": audio["first_nonzero_ready_ns"] - row["decision_ns"],
            "request_to_private_pcm": work[0]["end_ns"], "request_wall": row["wall_ns"],
            "request_cpu": row["cpu_ns"], "decoder_step": row["decoder_step_ns"],
            "create": sum(w["create_ns"] for w in work), "tts_cpu": sum(w["thread_cpu_ns"] for w in work),
            "decoder_overlap": sum(w["decoder_overlap_ns"] for w in work),
            "recognition_to_ready": ready - trace["recognized_ns"], "capture_to_ready": ready,
            "setup_to_ready": trace["setup_to_capture_ns"] + ready,
            "end_to_decision": offset + row["decision_ns"] - end, "end_to_ready": ready - end,
            "end_to_projected_first_nonzero": offset + audio["projected_first_nonzero_ns"] - end,
            "projected_stall": audio["projected_stall_ns"],
            "end_to_last_release": offset + audio["release_ns"][-1] - end,
        },
    }


def summarize(traces, signature):
    from scripts import decode_d45_results as audit

    rows = []
    for index, (trace, mode) in enumerate(zip(traces, d45.ORDER, strict=True)):
        audit.match(trace, index=index, mode=mode, signature_sha256=pin(signature))
        require(trace["delivery"]["audio"]["segments"] == traces[0]["delivery"]["audio"]["segments"],
                "changed_segments")
        rows.append(timings(trace, signature))
    pairs = []
    for indices in PAIRS:
        whole, split, preview = (rows[i]["ns"] for i in indices)
        pairs.append({
            "indices": list(indices), "split_minus_whole_ns": audit.difference(split, whole),
            "preview_minus_split_ns": audit.difference(preview, split),
            "preview_minus_whole_ns": audit.difference(preview, whole),
        })
    medians = {mode: {key: median(row["ns"][key] for row in rows[1:] if row["mode"] == mode)
                      for key in rows[0]["ns"]} for mode in audit.MODES}
    return {"first": rows[0], "warm": rows[1:], "paired": pairs, "warm_median_ns": medians}


def turn(session, streams, payload, trace, contract, folder, admitted):
    from decode_live_asr_gamma.pipeline import StreamingASR

    from scripts.decode_d47_clock import capture

    cpu = process_time_ns()
    start = perf_counter_ns()
    backend = StreamingASR.load(**streams)
    trace["asr_setup_ns"] = perf_counter_ns() - start
    try:
        checkpoint(trace["memory"], "asr_loaded")
    except BaseException:
        backend.close()
        raise
    origin, transcript = capture(session.agent.source, backend, payload, d42.SMOKE, trace)
    trace["setup_to_capture_ns"] = origin - start
    trace["admitted_to_capture_ns"] = origin - admitted
    checkpoint(trace["memory"], "asr_closed")
    trial, prompt, pcm = measure(session, transcript, trace, origin)
    trace["turn_cpu_ns"] = process_time_ns() - cpu
    signature = verify_delivery(trace, trial, prompt, pcm, contract)
    save_wave(folder, trace, signature, pcm)
    timings(trace, signature)
    trace["verified_ns"] = perf_counter_ns() - origin
    return signature


def serve(agent, streams, payload, contract, folder, report, admitted):
    import mlx.core as mx

    from inkling_duplex.sentence_preview import OnsetKokoro, OnsetSession
    from scripts import decode_d45_stage as stage
    from scripts import v6_call as calls
    from scripts.v6_sentence_preview_record import voice_runtime

    voice_runtime()
    require(stage.verify_voice() == contract.runtime, "voice_runtime")
    start = perf_counter_ns()
    voice = OnsetKokoro(cpu_bundle=calls.KOKORO, cpu_threads=1)
    with OnsetSession(agent.generator, agent.vocab, voice) as session:
        session.agent = agent
        session.warm()
        report["voice_warm_ns"] = perf_counter_ns() - start
        gc.collect()
        baseline = checkpoint(report["memory"], "before_turns", mx=mx)
        for index, mode in enumerate(d45.ORDER):
            trace = {"index": index, "mode": mode, "memory": {}}
            report["runs"].append(trace)
            signature = turn(session, streams, payload, trace, contract, folder, admitted)
            trace["released_streams"] = agent.generator.released
            require(trace["released_streams"] == index + 1, "language_stream_count")
            gc.collect()
            active = checkpoint(trace["memory"], "after_turn", mx=mx)
            trace["retained_mlx_delta_bytes"] = active - baseline
            require(active <= baseline + d42.CACHE_BYTES, "retained_activations")
    report["summary"] = summarize(report["runs"], signature)
    report["signature_sha256"] = pin(signature)
    report["first_admitted_to_ready_ns"] = (
        report["runs"][0]["admitted_to_capture_ns"] + report["summary"]["first"]["ns"]["capture_to_ready"]
    )


def resident(source, streams, payload, contract, digests, folder, report, admitted):
    from scripts import decode_d45_results as audit
    from scripts import decode_d46_stage as cast
    from scripts import v6_attention_reply as app
    from scripts import v6_call as calls
    from scripts import v6_prosem
    from scripts.reasoning_audio_repair import slim_weights as slim
    from scripts.reasoning_audio_repair.slim_pilot import bind

    require(v6_prosem.digest is cast.digest and slim.reference is cast.cpu_reference, "unexpected_loader")
    decode = report["decode"] = {}
    snapshot = cast.Snapshot(slim.PLAN["decoder"]["weights"], contract.authority["reference_pin"],
                             "sealed", digests, decode)
    with ExitStack() as loaders:
        def checked(backend):
            decoder, decode["loader"] = loaders.enter_context(d42.decoder_context(backend))
            return decoder

        start = perf_counter_ns()
        with bind(v6_prosem, "digest", snapshot.fingerprint), bind(slim, "reference", snapshot.reference):
            generator, render, vocab, stops, system, pins = app.language(load_decoder=checked)
        try:
            decode.update(language_setup_ns=perf_counter_ns() - start, context=pins["checkpoint"])
            require(snapshot.used and decode.pop("digests") == digests, "missing_table_audit")
            audit.match(decode, context=audit.CONTEXT, digest_table_sha256=contract.table,
                        digest_table_bytes=contract.table_bytes, cpu_reference_payload_bytes=0,
                        cpu_reference_postcast_bytes=0, checkpoint_bytes=1_746_942_600)
            checkpoint(report["memory"], "language_loaded")
            agent = app.AttentionReplies(None, source, FreshStreams(generator), render, vocab, stops, system,
                                         control="audio", audit=True)
            try:
                with calls.speech_environment():
                    serve(agent, streams, payload, contract, folder, report, admitted)
            finally:
                agent.invalidate()
                agent.generator = None
        finally:
            generator.invalidate()
            del generator
            gc.collect()
    audit.loader(decode, contract.authority)
    release = decode["loader"]["after_clear"]
    require(release["cache_bytes"] == 0 and release["active_bytes"] <= d42.CACHE_BYTES, "language_release")


def run(path, folder, report, admitted):
    from scripts import v6_attention_reply as app

    app.fresh_process()
    contract = registration()
    report.update(plan_sha256=contract.plan, table_receipt_sha256=contract.anchor, runtime=contract.runtime)
    digests = table(contract)
    checkpoint(report["memory"], "registered")
    import torch

    from scripts import v6_audio_call as call

    torch.set_num_threads(1)
    args = SimpleNamespace(asr="stream", control="audio")
    record, assets = app.speech_assets(args)
    require(assets["runtime"] == contract.runtime, "changed_speech_assets")
    start = perf_counter_ns()
    payload = input_bytes(path)
    report["input_read_ns"] = perf_counter_ns() - start
    start = perf_counter_ns()
    source = app.tone.TurnEncoder(app.tone.listen.load("gated"))
    report["listener_setup_ns"] = perf_counter_ns() - start
    gc.collect()
    checkpoint(report["memory"], "listener_loaded")
    resident(source, call.streams(args, record), payload, contract, digests, folder, report, admitted)
    del source
    gc.collect()
    checkpoint(report["memory"], "released")
    require(registration().plan == contract.plan, "changed_authority")


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    path = args.file.expanduser().resolve(strict=True)
    out = args.out.expanduser().absolute()
    require(out.parent == OUTPUT and out.resolve() == out, "use_new_out_decode_d47_directory")
    require(os.environ.get("MLX_ENABLE_TF32") == "0" and "mlx" not in sys.modules, "fresh_precision")
    os.chdir(ROOT)
    sys.path[:0] = [str(ROOT / name) for name in (
        "src", "scripts", "out/e2v_study/lib", "out/encoder_v6/lib", "out/encoder_v6/apple_inference/lib",
    )]
    from guard_spoken_reasoning import environment, preflight

    from scripts.local_gpu import acquire_gpu

    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = {
        "study": "D47", "status": "stopped", "playback": False, "external_guard_required": True,
        "memory": {}, "runs": [], "promotion": False, "live_latency_claim": False,
    }

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, stop)
    start = perf_counter_ns()
    try:
        preflight()
        os.environ.update(environment())
        with acquire_gpu("D47 paced public speech"), TemporaryDirectory(dir=out) as tmp:
            admitted = perf_counter_ns()
            report["preflight_ns"] = admitted - start
            folder = Path(tmp) / "replies"
            folder.mkdir(mode=0o700)
            run(path, folder, report, admitted)
            folder.rename(out / "replies")
        report["status"] = "matched"
    except BaseException as exc:
        report["error"] = type(exc).__name__
        trace = exc.__traceback__
        report["failure_lines"] = []
        while trace:
            name = Path(trace.tb_frame.f_code.co_filename).name
            if name.startswith("decode_d4") or name == "sentence_preview.py":
                report["failure_lines"].append([name, trace.tb_lineno])
            trace = trace.tb_next
        raise SystemExit("D47 stopped") from None
    finally:
        signal.signal(signal.SIGTERM, previous)
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        report["wall_ns"] = perf_counter_ns() - start
        report["process_cpu_ns"] = process_time_ns()
        report["children_cpu_ns"] = round((children.ru_utime + children.ru_stime) * 1e9)
        receipt = encoded(report) + b"\n"
        write_once(out / "model.json", receipt)
    print(encoded({"status": report["status"], "sha256": sha(receipt), "wall_ns": report["wall_ns"]}).decode())


if __name__ == "__main__":
    main()
