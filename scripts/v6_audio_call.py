import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import v6_call as calls
from scripts import v6_reply as reply

FIELDS = (
    "backend",
    "arm",
    "control",
    "bridge_sha",
    "audio_tokens",
    "prompt_tokens",
    "generated_count",
    "limited",
    "forward_seconds",
    "first_token_seconds",
    "tick_source",
    "encoder_seconds",
)


class VoiceReplies:
    def __init__(self, worker, complete, initial):
        self.worker = worker
        self.complete = complete
        self.initial = initial
        self.measurements = []

    def __call__(self, turn, current):
        if not current():
            return None
        return self.worker.submit(self.generate, turn, current).result()

    def generate(self, turn, current):
        if not current():
            return None
        start = perf_counter()
        n = len(turn.samples)
        previous = turn.previous if self.measurements else turn.previous or self.initial
        try:
            reply.validate_wave(turn.samples)
            reply.plain(turn.text)
            if previous is not None:
                reply.plain(previous)
            result = self.complete(turn.samples, turn.text, previous)
        except reply.InvalidTurn:
            self.measurements.append({"status": "invalid_input", "input_samples": n})
            return None
        if not current():
            status = "revoked"
        elif not result["speakable"]:
            status = "incomplete" if result["limited"] else "blocked"
        else:
            status = "spoken_candidate"
        self.measurements.append(
            {k: result[k] for k in FIELDS if k in result}
            | {
                "status": status,
                "input_samples": n,
                "ignored_tail_samples": 0 if result["control"] == "text" else n % 1280,
                "total_seconds": perf_counter() - start,
            }
        )
        return result["text"] if status == "spoken_candidate" else None


@contextmanager
def serving(arm, mode, backend, initial=None, *, shared=None, capture=None):
    if initial is not None:
        initial = reply.plain(initial)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="v6-audio-reply") as worker:
        options = {}
        if shared is not None:
            options["shared"] = shared
        if capture is not None:
            options["capture"] = capture
        resources = ExitStack()
        try:
            complete = worker.submit(
                resources.enter_context, reply.session(arm, mode, backend, **options)
            ).result()
            yield VoiceReplies(worker, complete, initial)
        finally:
            worker.submit(resources.close).result()


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Experimental local English calls with Qwen3.5 audio tokens"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", type=Path, help="Replay a WAV at its original pace")
    source.add_argument(
        "--mic", action="store_true", help="Open microphone and speaker without saving a recording"
    )
    parser.add_argument("--out", type=Path, help="New output directory for file replay")
    parser.add_argument("--previous", help="Preceding assistant sentence for a recorded clip")
    parser.add_argument("--arm", choices=reply.PLAN["arms"], default="paired")
    parser.add_argument("--control", choices=reply.MODES, default="audio")
    parser.add_argument("--asr", choices=("stream", "batch"), default="stream")
    parser.add_argument("--backend", choices=("torch", "mlx"), default="torch")
    parser.add_argument(
        "--share-ticks",
        action="store_true",
        help="Reuse the int8 word aligner's audio features for the small reply bridge",
    )
    args = parser.parse_args(argv)
    if args.share_ticks and (
        args.arm != "paired" or args.asr != "stream" or args.control != "audio"
    ):
        parser.error("Sharing requires --arm paired --asr stream --control audio")
    if args.mic and (args.out is not None or args.previous is not None):
        parser.error("--out and --previous apply only to file replay")
    return args


def streams(args, record):
    if args.asr == "batch":
        return {}
    config = record["profiles"]["batch"]
    return {
        "bundle": Path(config["affect_encoder"]),
        "head_path": Path(config["word_timing"]),
        "native_times": False,
    }


def verify_assets(args, record):
    from faster_whisper.utils import _MODELS

    from adaptive_s2s.asr import cached_model_path

    paths = dict(record["synthesis"])
    paths[calls.HOME / ".cache/adaptive-s2s/kokoro/voices-v1.0.bin"] = paths.pop("voices")
    if inputs := streams(args, record):
        from decode_live_asr_assets import verify

        verify()
        for name in [
            inputs["bundle"] / "readout.pt",
            inputs["bundle"] / "ticks.onnx",
            inputs["head_path"],
        ]:
            paths[name] = record["assets"][str(name)]
    calls.verify(paths)
    cached_model_path(_MODELS["base.en"])


def alignment(live, config, shared):
    if shared is None:
        return live.streaming_arguments(config)
    from decode_live_asr_gamma.pipeline import StreamingASR

    from inkling_duplex.streaming_asr import StreamingAdapter

    path = reply.ps.RESULTS / "audio_call_plan.json"
    spec = reply.ps.checked(path, reply.ps.committed(path))
    if {str(config["bundle"] / n) for n in ("ticks.onnx", "readout.pt")} != set(spec["clock"]):
        raise ValueError("Changed alignment bundle")
    calls.verify(spec["clock"])
    clock = StreamingASR.load(**config)
    try:
        return {"streaming_asr": StreamingAdapter(shared.attach(clock))}
    except BaseException:
        clock.close()
        raise


def run_call(args, record, agent, output, shared=None):
    from inkling_duplex.live import MicSource, wake_on_audio
    from scripts import v6_live as live

    settings = live.Settings(
        speculate=False, end_silence_s=record["profiles"]["batch"]["end_silence_s"]
    )
    source = live.FileSource(args.file, tail_s=12) if args.file else MicSource()
    voice = live.KokoroOnnxVoice(voice="af_heart", speed=1.0)
    recognizer = live.WhisperWordRecognizer(model_name="base.en", align_ctc=False)
    recognizer.words(np.zeros(16000, np.float32))
    voice.warm()
    parts = live.LiveComponents(
        recognizer, live.SileroStream(), live.StaticTurnEnd(), voice, None, audio_reply=agent
    )
    handoff = {"audio_handoff": wake_on_audio} if args.mic else {}
    with calls.open_source(source):
        return live.converse(
            source,
            settings,
            "",
            output,
            parts,
            **handoff,
            **alignment(live, streams(args, record), shared),
        )


def converse(args, record):
    from inkling_duplex.shared_ticks import SharedTicks

    output = calls.log_path(args)
    shared = SharedTicks() if args.share_ticks else None
    with (
        serving(args.arm, args.control, args.backend, args.previous, shared=shared) as agent,
        calls.speech_environment(),
    ):
        summary = run_call(args, record, agent, output, shared)
    report = {"asr": args.asr, "requests": agent.measurements, "latency": summary["latency"]}
    if output:
        reply.ps.write_json(output.with_name("model.json"), report)
        print(output, output.with_suffix(".wav"), output.with_name("model.json"), sep="\n")
        if not summary["endpoint_to_audio_s"]:
            raise SystemExit("Replay ended without a spoken reply")
    return report


def main(argv=None):
    import os
    import sys

    args = arguments(argv)
    if args.file:
        args.file = args.file.expanduser().resolve(strict=True)
        if not args.file.is_file():
            raise ValueError("Expected a file")
    if args.out:
        args.out = args.out.expanduser().absolute()
        if args.out.exists():
            raise FileExistsError(args.out)
    os.chdir(calls.host.ROOT)
    sys.path[:0] = [
        str(calls.host.ROOT / p)
        for p in ("src", "scripts", "out/e2v_study/lib", "out/encoder_v6/lib")
    ]
    if args.backend == "mlx":
        sys.path.append(str(calls.host.ROOT / "out/encoder_v6/apple_inference/lib"))
    from guard_spoken_reasoning import environment, preflight

    preflight()
    os.environ.update(environment())
    import torch

    torch.set_num_threads(1)
    manifest = calls.RUNTIME.relative_to(calls.host.ROOT)
    record = reply.ps.checked(manifest, reply.ps.committed(manifest))
    with calls.speech_environment():
        verify_assets(args, record)
    try:
        report = converse(args, record)
        print(json.dumps(report["latency"], indent=2))
    except KeyboardInterrupt:
        print("Call stopped", flush=True)


if __name__ == "__main__":
    main()
