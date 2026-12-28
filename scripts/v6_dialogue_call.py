import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter

from scripts import v6_delivery_call as call
from scripts import v6_delivery_pool as pool
from scripts import v6_delivery_pool_call as pooled


def respond(text, code, prior, mode, resources):
    import torch

    from inkling_duplex.delivery_tokens import DELIVERIES, SLOTS
    from inkling_duplex.spoken_history import InvalidDialogue, pack_dialogue

    data = call.data
    try:
        packed = pack_dialogue(
            resources.vocab,
            data.PLAN["system"],
            prior,
            text,
            code,
            mode,
            data.TRAINING["max_prompt"],
        )
    except InvalidDialogue as exc:
        raise call.reply.InvalidTurn("Unusable dialogue") from exc

    slots = torch.eye(len(DELIVERIES), dtype=torch.float32)[list(packed.codes)]
    ids, first, elapsed = resources.model.generate(
        torch.tensor([packed.ids]),
        data.FROZEN["pad"],
        resources.stops,
        data.PLAN["decoding"]["max_new_tokens"],
        bridge=resources.banks["requested"],
        slots=slots,
    )
    return call.reply.decode(resources.vocab, ids, resources.stops) | {
        "control": "hard",
        "backend": "mlx",
        "bridge_sha": resources.fingerprint,
        "history_exchanges": packed.exchanges,
        "prompt_tokens": len(packed.ids),
        "audio_tokens": len(packed.codes) * SLOTS,
        "first_token_seconds": first,
        "forward_seconds": elapsed,
    }


def complete(wave, text, prior, mode, resources):
    from scripts import v6_delivery_turn as delivery

    call.reply.validate_wave(wave)
    text = call.reply.plain(text)
    start = perf_counter()
    stream, origin = resources.source.take(wave, text)
    weights = delivery.weights_for(wave, "hard", lambda pcm: resources.estimate(stream))
    elapsed = perf_counter() - start
    code = int(weights.argmax())
    return respond(text, code, prior, mode, resources) | {
        "code": code,
        "tick_source": origin,
        "encoder_seconds": elapsed,
    }


class DialogueReplies(call.voice.VoiceReplies):
    def __init__(self, worker, resources, encoder, mode):
        from inkling_duplex.spoken_history import HeardHistory

        super().__init__(worker, self._answer, None)
        self.resources = resources
        self.arm = encoder + ".pooled"
        self.mode = mode
        self.history = HeardHistory()
        self._session = object()
        self._remembered = self._session

    def invalidate(self):
        self._session = object()

    def _answer(self, wave, text, previous):
        from inkling_duplex.spoken_history import Exchange

        prior = self.history.confirm(previous)
        result = complete(wave, text, prior, self.mode, self.resources)
        self._exchanges = result["history_exchanges"]
        if result["speakable"] and self.mode != "off":
            self.history.offer(Exchange(text.strip(), result["text"], result["code"]))
        return result | {"arm": self.arm}

    def generate(self, turn, current):
        session = self._session
        if session is not self._remembered:
            self.history.clear()
            self._remembered = session
        self._exchanges = 0
        reply = None
        try:
            reply = super().generate(turn, lambda: current() and session is self._session)
            if reply is not None:
                self.measurements[-1]["history_exchanges"] = self._exchanges
            return reply
        finally:
            if reply is None or session is not self._session:
                self.history.clear()


@contextmanager
def session(args):
    from inkling_duplex.spoken_history import DialogueDecoder
    from scripts import v6_delivery_turn as delivery
    from scripts import v6_turn_reply as language
    from scripts.local_gpu import acquire_gpu

    render, vocab, stops = delivery.language_assets()
    source, _ = call.listener(args.encoder)
    classifier, _ = pooled.readout(args.encoder)
    weights = [k for k in language.WEIGHTS if k.endswith(".safetensors")]
    banks = delivery.report.tables()
    digest = call.data.read("requested_dev")["record"]["outputs"]["table.pt"]
    with acquire_gpu("v6 dialogue"):
        resources = call.Resources(
            DialogueDecoder.load(language.snapshot(), weights),
            render,
            vocab,
            stops,
            banks,
            source,
            lambda stream: pooled.estimate(stream, classifier),
            digest,
        )
        try:
            yield resources
        finally:
            resources.model = None


@contextmanager
def serving(args):
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="dialogue") as worker:
        stack = ExitStack()
        try:
            resources = worker.submit(stack.enter_context, session(args)).result()
            agent = DialogueReplies(worker, resources, args.encoder, args.memory)
            stack.callback(agent.history.clear)
            yield agent, None if args.replay else resources.source
        finally:
            worker.submit(stack.close).result()


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Answer with pooled audio and up to two confirmed exchanges"
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--mic", action="store_true")
    inputs.add_argument("--file", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--encoder", choices=pool.SOURCES, default="continued.all.32677")
    parser.add_argument(
        "--replay", action="store_true", help="Compute all audio features at the endpoint"
    )
    parser.add_argument("--memory", choices=("off", "words", "audio"), default="audio")
    parser.add_argument(
        "--fallback",
        choices=("whisper", "bounded", "moonshine", "single"),
        default="whisper",
        help="Recognizer for overlap checks and endpoint fallback",
    )
    args = parser.parse_args(argv)
    if args.mic and args.out is not None:
        parser.error("Recordings can only be saved with --file")
    args.mode = "hard"
    args.asr = "stream"
    return args


def dialogue_voice(voice_type, discard, **kwargs):
    class DialogueVoice(voice_type):
        def cancel(self):
            discard()
            return super().cancel()

    return DialogueVoice(**kwargs)


def run_dialogue(args, record, agent, output, shared):
    from inkling_duplex.live import MicSource, wake_on_audio
    from scripts import v6_live as live
    from scripts.v6_dialogue_asr import warmed

    settings = live.Settings(
        speculate=False, end_silence_s=record["profiles"]["batch"]["end_silence_s"]
    )
    source = live.FileSource(args.file, tail_s=12) if args.file else MicSource()
    voice = dialogue_voice(live.KokoroOnnxVoice, agent.invalidate, voice="af_heart", speed=1.0)
    with warmed(args.fallback) as recognizer:
        voice.warm()
        parts = live.LiveComponents(
            recognizer, live.SileroStream(), live.StaticTurnEnd(), voice, None, audio_reply=agent
        )
        handoff = {"audio_handoff": wake_on_audio} if args.mic else {}
        with call.voice.calls.open_source(source):
            return live.converse(
                source,
                settings,
                "",
                output,
                parts,
                **handoff,
                **call.voice.alignment(live, call.voice.streams(args, record), shared),
            )


def converse(args, record):
    output = call.voice.calls.log_path(args)
    with serving(args) as (agent, source), call.voice.calls.speech_environment():
        summary = run_dialogue(args, record, agent, output, source)
    result = {
        "asr": args.asr,
        "memory": args.memory,
        "fallback": args.fallback,
        "requests": agent.measurements,
        "latency": summary["latency"],
    }
    if output:
        path = output.with_name("model.json")
        call.reply.ps.write_json(path, result)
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
    root = call.voice.calls.host.ROOT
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
    path = call.voice.calls.RUNTIME.relative_to(root)
    record = call.reply.ps.checked(path, call.reply.ps.committed(path))
    with call.voice.calls.speech_environment():
        call.voice.verify_assets(args, record)
    try:
        print(json.dumps(converse(args, record)["latency"], indent=2))
    except KeyboardInterrupt:
        print("Call stopped", flush=True)


if __name__ == "__main__":
    main()
