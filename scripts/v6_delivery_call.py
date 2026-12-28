import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts import v6_audio_call as voice
from scripts import v6_delivery_data as data
from scripts import v6_reply as reply

ENCODERS = data.PLAN["recognition"]["models"][1:]
PRIMARY = data.PLAN["primary"]["comparison"][0]
ACOUSTIC = ("audio", "hard", "randomized")


@dataclass
class Resources:
    model: object
    render: object
    vocab: object
    stops: list
    banks: dict
    source: object
    estimate: object
    fingerprint: str | None = None


def posterior(stream, calibration, classifier):
    import torch

    from scripts import v6_delivery_probe as probe
    from scripts.v6_evaluate import calibrated

    net = stream.runtime.model
    with torch.inference_mode():
        hidden = torch.cat(stream.segments, dim=1)
        pooled = net.pool(hidden, torch.ones(hidden.shape[:2], dtype=torch.bool))
        actor = net.head(pooled).numpy()
        heard = calibrated(actor, net.listener(pooled).numpy(), calibration)
        features = np.column_stack((heard, actor))
    return probe.probabilities(classifier, features)[0]


def listener(name):
    from adaptive_s2s.affect_runtime import AffectRuntime
    from inkling_duplex.turn_encoder import TurnEncoder
    from scripts import v6_delivery_turn as turn

    classifier, (network, calibration) = turn.acoustic_models(name)
    source = TurnEncoder(AffectRuntime(network))

    def estimate(stream):
        return posterior(stream, calibration, classifier)

    return source, estimate


@contextmanager
def session(args):
    from scripts import v6_delivery_turn as turn
    from scripts.local_gpu import acquire_gpu

    render, vocab, stops = turn.language_assets()
    source, estimate = listener(args.encoder) if args.mode in ACOUSTIC else (None, None)
    banks = {}
    digest = None
    if args.mode != "text":
        banks = turn.report.tables()
        study = "randomized" if args.mode == "randomized" else "requested"
        digest = data.read(study + "_dev")["record"]["outputs"]["table.pt"]
    with acquire_gpu("v6 delivery call"):
        resources = Resources(
            reply.load_decoder("mlx"), render, vocab, stops, banks, source, estimate, digest
        )
        try:
            yield resources
        finally:
            resources.model = None


def complete(wave, text, mode, resources):
    from scripts import v6_delivery_turn as turn

    text = reply.plain(text)
    origin = "none"

    def estimate(pcm):
        nonlocal origin
        stream, origin = resources.source.take(pcm, text)
        return resources.estimate(stream)

    result = turn.decide(
        wave,
        text,
        mode,
        estimate,
        resources.banks,
        resources.render,
        resources.vocab,
        resources.stops,
        resources.model,
    )
    return result | {
        "control": mode,
        "backend": "mlx",
        "audio_tokens": result["slots"],
        "tick_source": origin,
        "bridge_sha": resources.fingerprint,
    }


@contextmanager
def serving(args):
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="v6-delivery") as worker:
        stack = ExitStack()
        try:
            resources = worker.submit(stack.enter_context, session(args)).result()

            def current_turn(wave, text, previous):
                return complete(wave, text, args.mode, resources) | {
                    "arm": args.encoder if args.mode in ACOUSTIC else None
                }

            agent = voice.VoiceReplies(worker, current_turn, None)
            yield agent, None if args.replay else resources.source
        finally:
            worker.submit(stack.close).result()


def converse(args, record):
    output = voice.calls.log_path(args)
    with serving(args) as (agent, source), voice.calls.speech_environment():
        summary = voice.run_call(args, record, agent, output, source)
    if args.mode == "uniform":
        for row in agent.measurements:
            if "ignored_tail_samples" in row:
                row["ignored_tail_samples"] = 0
    report = {
        "asr": args.asr,
        "current_turn_only": True,
        "requests": agent.measurements,
        "latency": summary["latency"],
    }
    if output:
        reply.ps.write_json(output.with_name("model.json"), report)
        print(output, output.with_suffix(".wav"), output.with_name("model.json"), sep="\n")
        if not summary["endpoint_to_audio_s"]:
            raise SystemExit("Replay ended without a spoken reply")
    return report


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Experimental independent English voice turns with learned delivery tokens"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", type=Path, help="Replay a WAV at normal speed")
    source.add_argument(
        "--mic", action="store_true", help="Use the microphone and speaker without saving audio"
    )
    parser.add_argument("--out", type=Path, help="New output directory for replay")
    parser.add_argument("--encoder", choices=ENCODERS, default=PRIMARY)
    parser.add_argument("--mode", choices=(*ACOUSTIC, "uniform", "text"), default="audio")
    parser.add_argument(
        "--replay", action="store_true", help="Run the delivery encoder only at the speech endpoint"
    )
    args = parser.parse_args(argv)
    if args.mic and args.out is not None:
        parser.error("An output directory is only valid with --file")
    if args.replay and args.mode not in ACOUSTIC:
        parser.error("--replay requires an acoustic mode")
    args.asr = "stream"
    return args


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
        str(root / path)
        for path in (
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
    record = reply.ps.checked(path, reply.ps.committed(path))
    with voice.calls.speech_environment():
        voice.verify_assets(args, record)
    try:
        print(json.dumps(converse(args, record)["latency"], indent=2))
    except KeyboardInterrupt:
        print("Call stopped", flush=True)


if __name__ == "__main__":
    main()
