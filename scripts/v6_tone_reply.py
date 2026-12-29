import argparse
import hashlib
import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np

from inkling_duplex.endpoint_audio import EndpointAudio
from inkling_duplex.tone_reply import CONTROLS, ToneReplies
from inkling_duplex.turn_encoder import TICK, TurnEncoder
from scripts import v6_tone_listen as listen


def options(argv=None):
    parser = argparse.ArgumentParser(
        description="Speak using a causal listener and a contextual Qwen readout"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mic", action="store_true")
    source.add_argument("--file", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--encoder", choices=listen.ARMS, default="gated")
    parser.add_argument("--control", choices=CONTROLS, default="audio")
    parser.add_argument(
        "--mode",
        choices=("call", "early", "delayed", "complete"),
        default="call",
        help="Call uses live endpoint detection. Other modes use one isolated recording.",
    )
    parser.add_argument(
        "--fallback", choices=("whisper", "bounded", "moonshine", "single"), default="bounded"
    )
    parser.add_argument(
        "--replay", action="store_true", help="Encode audio after recognition instead of on arrival"
    )
    parser.add_argument(
        "--audit", action="store_true", help="Record numeric digests for local replay"
    )
    args = parser.parse_args(argv)
    if args.mic and (args.out or args.audit or args.mode != "call"):
        parser.error("Microphone mode permits only unrecorded live calls")
    if args.file and not args.out:
        parser.error("Choose a new --out directory for file mode")
    if args.control in ("text", "neutral") and args.replay:
        parser.error("Audio replay needs a listener")
    args.asr = "stream"
    return args


def verified(path, expected):
    if path.is_symlink() or path.stat().st_size > 4_000_000:
        raise ValueError("Unexpected readout artifact")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Readout digest mismatch")
    return raw


def precision(env, modules):
    setting = env.get("MLX_ENABLE_TF32")
    if setting != "0" and (setting is not None or "mlx.core" in modules):
        raise RuntimeError("Start a fresh process with MLX_ENABLE_TF32=0 for the tone readout")
    env["MLX_ENABLE_TF32"] = "0"


def language():
    precision(os.environ, sys.modules)
    import torch

    from scripts import run_v6_tone_rollout as roll
    from scripts import v6_reply as reply
    from scripts import v6_reply_data as assets
    from scripts import v6_tone_data as data
    from scripts.v6_tone_generate import ToneGenerator

    roll.ps.committed(roll.PLAN)
    inputs = roll.ps.checked(data.INPUTS, roll.ps.committed(data.INPUTS))
    plan = data.census.DESIGN
    if (
        roll.ps.committed(plan) != data.CFG["pins"][str(plan)]
        or roll.ps.committed(data.PLAN) != inputs["pins"][str(data.PLAN)]
        or assets.FROZEN != data.CFG["backbone"]
        or assets.qd.vocabulary_pins() != inputs["tokenizer"]
        or inputs["cap"] != 192
    ):
        raise ValueError("Unexpected prompt, language model or readout specification")
    evidence = roll.ps.checked(roll.PRED, roll.ps.committed(roll.PRED))
    trained = evidence["training_receipt"]
    if (
        roll.PARENT.name != evidence["job"]
        or trained["model_sha"] != roll.CFG["anchor"]["model_sha"]
    ):
        raise ValueError("Unmatched language model or training run")
    digest = trained["outputs"]["context.pt"]
    if digest != roll.CFG["anchor"]["state"]:
        raise ValueError("Context changed")
    raw = verified(roll.PARENT / "context.pt", digest)
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    raw = verified(data.path("initial"), inputs["files"]["initial"]["sha"])
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        support = archive["support"]
    render, _, stops = assets.tokenizer()
    if stops != inputs["stops"]:
        raise ValueError("Stop tokens changed")
    params = {key: array.numpy() for key, array in state.items()}
    decoder = ToneGenerator(reply.load_decoder("mlx"), params, support)
    return decoder, render, render.args[0], stops, data.census.CFG["system"], digest


@contextmanager
def session(worker, args):
    from scripts import v6_reply_stream as stream

    with stream.lease("mlx"):
        source = (
            TurnEncoder(listen.load(args.encoder)) if args.control in ("audio", "mix") else None
        )
        decoder, render, vocab, stops, system, digest = language()
        agent = ToneReplies(
            worker,
            source,
            decoder,
            render,
            vocab,
            stops,
            system,
            control=args.control,
            audit=args.audit,
        )
        try:
            yield agent, None if args.replay else source, digest
        finally:
            agent.invalidate()
            agent.generator = None
            del decoder


@contextmanager
def serving(args):
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="tone-reply") as worker:
        stack = ExitStack()
        try:
            yield worker.submit(stack.enter_context, session(worker, args)).result()
        finally:
            worker.submit(stack.close).result()


def recognize(clock, pcm):
    item = clock.begin()
    costs = []
    try:
        for i in range(0, len(pcm), TICK):
            start = perf_counter()
            item.push(pcm[i : i + TICK])
            costs.append(perf_counter() - start)
        end = perf_counter()
        final = item.finish()
    except BaseException:
        item.cancel()
        raise
    if final.status != "ok" or not final.speech or not final.speech.text.strip():
        raise ValueError("No usable recognition for the recording")
    turn = EndpointAudio.capture(pcm, final.speech.text, [])
    return turn, {
        "blocks": len(costs),
        "max_push_s": max(costs),
        "push_s": sum(costs),
        "finish_s": perf_counter() - end,
        "over_80ms": sum(t > 0.080 for t in costs),
    }


def isolated(args, record, agent, source, folder):
    import soundfile as sf
    from decode_live_asr_gamma.pipeline import StreamingASR

    from inkling_duplex.phrase_delivery import speak
    from inkling_duplex.speech import OUTPUT_RATE, KokoroOnnxVoice
    from scripts import v6_audio_call as call
    from scripts import v6_reply as reply

    pcm = reply.recording(args.file)
    voice = KokoroOnnxVoice(voice="af_heart", speed=1.0, cpu_threads=1)
    voice.warm()
    backend = StreamingASR.load(**call.streams(args, record))
    clock = backend
    try:
        if source is not None:
            clock = source.attach(backend)
        turn, timings = recognize(clock, pcm)
        ready = speak(agent, turn, voice, lambda: True, mode=args.mode)
    finally:
        clock.close()
    if len(ready.samples):
        with sf.SoundFile(
            folder / "reply.wav", mode="x", samplerate=OUTPUT_RATE, channels=1, subtype="FLOAT"
        ) as wav:
            wav.write(ready.samples)
    return {
        "timing": timings,
        "delivery": ready.metrics,
        "samples": len(ready.samples),
        "rate": OUTPUT_RATE,
    }, bool(len(ready.samples))


def save(path, info):
    blob = json.dumps(info, allow_nan=False, indent=2)
    with path.open("x") as file:
        file.write(blob + "\n")


def run(args, record):
    from scripts import v6_call as calls
    from scripts.v6_dialogue_call import run_dialogue

    output = calls.log_path(args)
    with serving(args) as (agent, source, digest), calls.speech_environment():
        if args.mode == "call":
            summary = run_dialogue(args, record, agent, output, source)
            timing = summary["latency"]
            success = bool(summary["endpoint_to_audio_s"])
        else:
            timing, success = isolated(args, record, agent, source, output.parent)
    if output:
        save(
            output.with_name("model.json"),
            {
                "mode": args.mode,
                "control": args.control,
                "encoder": args.encoder if agent.source is not None else None,
                "replay": args.replay,
                "readout_sha256": digest,
                "mlx_tf32": False,
                "requests": agent.measurements,
                "timing": timing,
            },
        )
    if output and not success:
        raise SystemExit("No audio produced. The local receipt contains the reason.")
    return timing


def main(argv=None):
    args = options(argv)
    precision(os.environ, sys.modules)
    if args.file:
        args.file = args.file.expanduser().resolve(strict=True)
        if not args.file.is_file():
            raise ValueError("Expected a recording")
        args.out = args.out.expanduser().absolute()
        if args.out.exists():
            raise FileExistsError(args.out)
    root = Path(__file__).resolve().parents[1]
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

    from scripts import v6_audio_call as call
    from scripts import v6_prosem as ps

    torch.set_num_threads(1)
    path = call.calls.RUNTIME.relative_to(root)
    record = ps.checked(path, ps.committed(path))
    with call.calls.speech_environment():
        call.verify_assets(args, record)
    try:
        print(json.dumps(run(args, record), indent=2, allow_nan=False))
    except KeyboardInterrupt:
        print("Call stopped", flush=True)


if __name__ == "__main__":
    main()
