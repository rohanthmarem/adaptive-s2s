import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter

from scripts import v6_audio_call as voice
from scripts import v6_native_code_live as native
from scripts import v6_reply_stream as stream

reply = stream.reply


class InterruptibleReplies(voice.VoiceReplies):
    def __init__(self, worker, complete, initial):
        super().__init__(worker, complete, initial)
        self._session = object()

    def invalidate(self):
        self._session = object()

    def __call__(self, turn, current):
        session = self._session
        return super().__call__(turn, lambda: session is self._session and current())


class Responder:
    def __init__(self, args, stack):
        from inkling_duplex.turn_encoder import TurnEncoder

        stamp = stream.verified()
        self.render, self.vocab, self.stops = stream.language(stamp)
        self.backend = args.backend
        self.control = args.control
        self.slot_proof = [] if getattr(args, "slot_proof", False) else None
        audio = args.control != "text"
        if args.encoder in native.NATIVE:
            self.weights, runtime = native.load(args.encoder, stamp, audio)
        elif args.encoder == "direction":
            from scripts import v6_direction_live

            self.weights, runtime = v6_direction_live.load(stamp, audio)
        elif args.encoder == "context":
            from scripts import v6_context_reply_live

            self.weights, runtime = v6_context_reply_live.load(stamp, audio)
        elif args.encoder == "listener":
            from scripts import v6_listener_reply_live

            self.weights, runtime = v6_listener_reply_live.load(stamp, audio)
        else:
            self.weights = stream.checkpoint(args.encoder)
            runtime = stream.encoder(args.encoder, stamp) if audio else None
        self.source = TurnEncoder(runtime) if audio else None
        stack.enter_context(stream.lease(args.backend))
        self.model = reply.load_decoder(stream.engine(args.backend))
        if args.encoder not in native.NATIVE and args.control != "disabled":
            stack.enter_context(self.weights.connect(self.model, args.backend))
        stack.callback(self.close)

    def close(self):
        self.model = None

    def __call__(self, wave, text, previous):
        import torch

        if self.model is None:
            raise RuntimeError("The decoder is no longer active")
        reply.validate_wave(wave)
        reply.plain(text)
        if previous is not None:
            reply.plain(previous)
        with torch.inference_mode():
            start = perf_counter()
            output, origin = (None, "text") if self.source is None else self.source.take(wave, text)
            if self.weights.name in native.NATIVE:
                ids, features, values = self.weights.prepare(
                    self.render, text, previous, output, self.control
                )
                elapsed = perf_counter() - start
            else:
                values = (
                    None
                    if output is None
                    else stream.slots(output.bridge_ticks(), len(wave), self.weights.width)
                )
                elapsed = perf_counter() - start
                mode = {"disabled": "audio", "original": "zero"}.get(self.control, self.control)
                ids, features = reply.prepare(
                    self.render, text, previous, self.weights.bridge, values, mode
                )
            tokens, timing = reply.generate(
                self.model, ids, features, self.stops, stream.engine(self.backend)
            )
            if getattr(self, "slot_proof", None) is not None:
                from scripts.v6_listener_reply_proof import checksums

                self.slot_proof.append(checksums(values, ids, tokens, encoder=self.weights.name))
        return (
            reply.decode(self.vocab, tokens, self.stops)
            | timing
            | {
                "backend": self.backend,
                "tick_source": origin,
                "encoder_seconds": elapsed,
                "arm": self.weights.name,
                "control": self.control,
                "bridge_sha": self.weights.digest,
                "audio_tokens": 0 if values is None else values.shape[1],
                "prompt_tokens": ids.shape[1],
            }
        )


@contextmanager
def serving(args):
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="speech-adapter") as worker:
        stack = ExitStack()
        try:
            complete = worker.submit(Responder, args, stack).result()
            agent = InterruptibleReplies(worker, complete, None)
            yield agent, None if args.replay else complete.source
        finally:
            worker.submit(stack.close).result()


def arguments(argv=None):
    from scripts.v6_dialogue_asr import FALLBACKS

    parser = argparse.ArgumentParser(
        description="Experimental streaming speech-conditioned Qwen replies"
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--file", type=Path)
    inputs.add_argument("--mic", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--encoder",
        choices=(*stream.PLAN["models"], "listener", "context", "direction", *native.NATIVE),
        required=True,
    )
    parser.add_argument("--backend", choices=("mlx", "folded"), default="mlx")
    parser.add_argument(
        "--control",
        choices=("audio", "text", "disabled", "original", "zero"),
        default="audio",
        help="Original keeps the frozen speech bridge and decoder adapters, disabled removes the decoder adapters",
    )
    parser.add_argument("--replay", action="store_true")
    parser.add_argument(
        "--slot-proof",
        action="store_true",
        help="Record listener feature and token checksums for offline replay",
    )
    parser.add_argument(
        "--fallback",
        choices=FALLBACKS,
        default="whisper",
        help="Recognizer for overlap checks and final ASR fallback",
    )
    args = parser.parse_args(argv)
    if args.mic and args.out is not None:
        parser.error("Only file mode permits recording")
    if args.replay and args.control == "text":
        parser.error("No audio to replay in text mode")
    if args.encoder in native.NATIVE:
        if args.backend != "mlx" or args.control not in {"audio", "zero", "text"}:
            parser.error("Native tokens require MLX and audio, zero or text")
    elif args.control == "zero":
        parser.error("Zero embeddings require native tokens")
    if args.control == "original" and args.encoder not in {"context", "direction"}:
        parser.error("Original audio prefix requires context or direction")
    if args.slot_proof and (
        not args.file
        or not args.out
        or args.encoder not in {"listener", "context", "direction", *native.NATIVE}
        or args.control != "audio"
    ):
        parser.error("Slot verification needs a supported encoder, audio, file and output")
    args.asr = "stream"
    return args


def converse(args, record):
    from scripts.v6_dialogue_call import run_dialogue

    output = voice.calls.log_path(args)
    with serving(args) as (agent, source), voice.calls.speech_environment():
        summary = run_dialogue(args, record, agent, output, source)
    result = {
        "asr": args.asr,
        "fallback": args.fallback,
        "encoder": args.encoder,
        "backend": args.backend,
        "control": args.control,
        "replay": args.replay,
        "requests": agent.measurements,
        "latency": summary["latency"],
    }
    if getattr(args, "slot_proof", False):
        from scripts import v6_listener_reply_proof as proof

        result["slot_proof"] = agent.complete.slot_proof
        result["source_audio_sha"] = proof.digest(args.file)
        result["capture_blob"] = proof.capture_blob()
    if output:
        path = output.with_name("model.json")
        stream.ps.write_json(path, result)
        print(output, output.with_suffix(".wav"), path, sep="\n")
        if not summary["endpoint_to_audio_s"]:
            raise SystemExit("Replay ended without a spoken reply")
    return result


def main(argv=None):
    args = arguments(argv)
    if args.file:
        args.file = args.file.expanduser().resolve(strict=True)
        if not args.file.is_file():
            raise ValueError("Expected a WAV file")
    if args.out:
        args.out = args.out.expanduser().absolute()
        if args.out.exists():
            raise FileExistsError(args.out)
    root = voice.calls.host.ROOT
    os.chdir(root)
    sys.path[:0] = [
        str(root / p)
        for p in (
            "src",
            "scripts",
            "out/e2v_study/lib",
            "out/encoder_v6/lib",
            "out/encoder_v6/apple_inference/lib",
        )
    ]
    from guard_spoken_reasoning import environment, preflight

    preflight()
    os.environ.update(environment())
    import torch

    torch.set_num_threads(1)
    path = voice.calls.RUNTIME.relative_to(root)
    record = stream.ps.checked(path, stream.ps.committed(path))
    with voice.calls.speech_environment():
        voice.verify_assets(args, record)
    try:
        print(json.dumps(converse(args, record)["latency"], indent=2))
    except KeyboardInterrupt:
        print("Call stopped", flush=True)


if __name__ == "__main__":
    main()
