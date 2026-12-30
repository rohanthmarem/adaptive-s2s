from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns, process_time_ns
from types import SimpleNamespace


def capture(source, backend, pcm, replay, report):
    from inkling_duplex.tone_reply import _usable
    from scripts import v6_attention_reply as app

    clock = backend
    try:
        if not replay:
            clock = source.attach(backend)
        start = perf_counter_ns()
        turn, report["recognition"] = app.tone.recognize(clock, pcm)
        recognized = perf_counter_ns()
        report.update(recognized_ns=recognized, recognition_ns=recognized - start)
        if not _usable(turn.samples, turn.text):
            raise ValueError("Unusable speech turn")
        cue = app.AttentionReplies(
            None, source, None, None, SimpleNamespace(all_special_ids=app.parity.STOPS),
            app.parity.STOPS, None, control="audio", audit=True,
        )
        row = {
            "input_samples": len(turn.samples),
            "asr_sha256": hashlib.sha256(turn.text.encode()).hexdigest(),
        }
        cue._cue(turn, row)
        if row["tick_source"] != ("replay" if replay else "stream"):
            raise ValueError("Wrong listener clock")
        report["cue"] = row
        report["cue_ready_ns"] = perf_counter_ns() - recognized
        return turn.text
    finally:
        clock.close()


def listen(job, report):
    from scripts import decode_d42 as prior
    from scripts import v6_attention_reply as app
    from scripts import v6_audio_call as call

    path = Path(job["file"])
    prior.check_input(path, prior.SMOKE)
    pcm = call.reply.recording(path)
    if app.pcm_sha256(pcm) != prior.SMOKE:
        raise ValueError("Changed AMI waveform")
    args = SimpleNamespace(asr="stream", control="audio")
    record, assets = app.speech_assets(args)
    report["runtime"] = assets["runtime"]
    start = perf_counter_ns()
    source = app.tone.TurnEncoder(app.tone.listen.load("gated"))
    report["listener_setup_ns"] = perf_counter_ns() - start
    with call.calls.speech_environment():
        from decode_live_asr_gamma.pipeline import StreamingASR

        start = perf_counter_ns()
        backend = StreamingASR.load(**call.streams(args, record))
        report["asr_setup_ns"] = perf_counter_ns() - start
        return capture(source, backend, pcm, job["replay"], report)


def verify_voice():
    from adaptive_s2s import tts
    from scripts import v6_attention_reply as app
    from scripts import v6_call as calls

    raw = app.parity._committed(calls.RUNTIME.relative_to(app.ROOT))
    paths = json.loads(raw)["synthesis"]
    if tts.CACHE != Path.home() / ".cache/adaptive-s2s/kokoro" or (calls.KOKORO / "contour.json").exists():
        raise ValueError("Expected isolated Accelerate Kokoro")
    paths[tts.CACHE / "voices-v1.0.bin"] = paths.pop("voices")
    calls.verify(paths)
    return app.parity._sha(raw)


def decode(job, report):
    from scripts import decode_d42 as prior
    from scripts import v6_attention_reply as app
    from scripts import v6_call as calls

    with calls.speech_environment():
        from scripts import decode_d45_delivery as delivery

    with ExitStack() as loaders:
        def checked(backend):
            decoder, report["loader"] = loaders.enter_context(prior.decoder_context(backend))
            return decoder

        start = perf_counter_ns()
        generator, render, vocab, stops, system, pins = app.language(load_decoder=checked)
        report["language_setup_ns"] = perf_counter_ns() - start
        report["context"] = pins["checkpoint"]
        try:
            with calls.speech_environment():
                expected = job["expected"]
                prompt, code = delivery.prompt_for(
                    render, system, job["transcript"], job["cue"], expected
                )
                agent = app.AttentionReplies(
                    None, job["cue"], generator, render, vocab, stops, system,
                    control="audio", audit=True,
                )
                try:
                    if job["mode"] == "complete":
                        report["decode_start_ns"] = perf_counter_ns()
                        text, report["request"] = delivery.complete(agent, prompt, code, expected)
                        return text
                    from inkling_duplex.sentence_preview import OnsetKokoro
                    from scripts.decode_d45 import ORDER

                    if job["mode"] != "early" or tuple(job["order"]) != ORDER or not expected["eligible"]:
                        raise ValueError("Expected explicit approved private preview comparison")
                    report["runtime"] = verify_voice()
                    voice = OnsetKokoro(cpu_bundle=calls.KOKORO, cpu_threads=1)
                    pcm = delivery.compare(agent, voice, prompt, code, expected, job["order"], report)
                    return checked_pcm(pcm, expected, report)
                finally:
                    agent.invalidate()
                    agent.generator = None
        finally:
            generator.invalidate()
            del generator


def checked_pcm(pcm, expected, report):
    import base64

    import numpy as np

    from scripts import v6_attention_reply as app

    if (
        not isinstance(pcm, np.ndarray) or pcm.dtype != np.float32 or pcm.ndim != 1
        or len(pcm) != expected["samples"] or not np.isfinite(pcm).all() or not pcm.any()
        or app.pcm_sha256(pcm) != expected["pcm_sha256"]
    ):
        raise ValueError("Changed D42 output PCM")
    report["samples"] = len(pcm)
    report["pcm_sha256"] = app.pcm_sha256(pcm)
    report["pcm_verified_ns"] = perf_counter_ns()
    return base64.b64encode(pcm.astype("<f4", copy=False)).decode("ascii")


def synthesize(job, report):
    from inkling_duplex.phrase_delivery import speak
    from inkling_duplex.speech import KokoroOnnxVoice
    from scripts import v6_call as calls

    with calls.speech_environment():
        from scripts.decode_d45_delivery import exact, identity

        text = job["text"]
        exact(identity(text), job["identity"], ("text_sha256", "sentence_sha256"))
        report["runtime"] = verify_voice()
        start = perf_counter_ns()
        voice = KokoroOnnxVoice(voice="af_heart", speed=1.0, cpu_threads=1)
        voice.warm()
        report["voice_warm_ns"] = perf_counter_ns() - start
        report["synthesis_start_ns"] = perf_counter_ns()
        ready = speak(lambda *_: text, None, voice, lambda: True, mode="complete")
        report["delivery"] = ready.metrics
        return checked_pcm(ready.samples, job["expected"], report)


def work(job, report):
    from scripts import v6_attention_reply as app

    app.fresh_process()
    if os.getppid() != job["owner"] or os.getpgrp() != job["group"]:
        raise RuntimeError("Missing D45 supervisor")
    os.fstat(job["lock"])
    if job["stage"] in ("listen", "decode"):
        import torch

        torch.set_num_threads(1)
    return {"listen": listen, "decode": decode, "synthesize": synthesize}[job["stage"]](job, report)


def main():
    pipe = os.dup(1)
    with open(os.devnull, "wb") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    report = {"pid": os.getpid(), "begin_ns": perf_counter_ns()}
    result = {"report": report}
    try:
        root = Path(__file__).resolve().parents[1]
        sys.path[:0] = [
            str(root / p) for p in (
                "src", "scripts", "out/e2v_study/lib", "out/encoder_v6/lib",
                "out/encoder_v6/apple_inference/lib",
            )
        ]
        from guard_spoken_reasoning import usage

        result["handoff"] = work(json.load(sys.stdin), report)
        memory = usage(os.getpid())
        report["peak_physical_bytes"] = memory.peak_physical_bytes
    except BaseException as exc:
        result.pop("handoff", None)
        result["error"] = type(exc).__name__
        trace = exc.__traceback__
        report["failure_lines"] = []
        while trace:
            name = Path(trace.tb_frame.f_code.co_filename).name
            if name in ("decode_d45_stage.py", "decode_d45_delivery.py", "decode_d45.py"):
                report["failure_lines"].append([name, trace.tb_lineno])
            trace = trace.tb_next
    report.update(
        end_ns=perf_counter_ns(), process_cpu_ns=process_time_ns(),
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        imported=[name for name in (
            "torch", "onnxruntime", "mlx.core", "mlx_lm", "transformers", "faster_whisper",
        ) if name in sys.modules],
    )
    with os.fdopen(pipe, "wb") as writer:
        writer.write(json.dumps(result, allow_nan=False).encode())
    return int("error" in result)


if __name__ == "__main__":
    sys.exit(main())
