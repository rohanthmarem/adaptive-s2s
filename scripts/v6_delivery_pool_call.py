import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

from scripts import v6_delivery_call as call
from scripts import v6_delivery_pool as pool
from scripts import v6_delivery_probe as probe


def readout(encoder):
    runs = pool.need_trained()
    name = encoder + ".pooled"
    return pool.classifier(name, runs), runs[name]["sha256"]


def estimate(stream, classifier):
    import torch

    if not stream.segments:
        raise ValueError("No complete 80 ms encoder step")
    with torch.inference_mode():
        hidden = torch.cat(stream.segments, dim=1)
        valid = torch.ones_like(hidden[..., 0], dtype=torch.bool)
        values = stream.runtime.model.pool(hidden, valid)
        if values.ndim != 2 or len(values) != 1:
            raise ValueError("Expected one pooled turn")
        return probe.probabilities(classifier, values.cpu().numpy())[0]


@contextmanager
def serving(args):
    def setup(stack):
        resources = stack.enter_context(call.session(args))
        classifier, fingerprint = readout(args.encoder)
        resources.estimate = lambda stream: estimate(stream, classifier)

        def reply(wave, text, previous):
            return call.complete(wave, text, "hard", resources) | {
                "arm": args.encoder + ".pooled",
                "readout_sha": fingerprint,
            }

        return reply, None if args.replay else resources.source

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pooled-delivery") as worker:
        stack = ExitStack()
        try:
            complete, source = worker.submit(setup, stack).result()
            yield call.voice.VoiceReplies(worker, complete, None), source
        finally:
            worker.submit(stack.close).result()


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Select a single learned speech code from pooled audio"
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--mic", action="store_true")
    inputs.add_argument("--file", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--encoder", choices=pool.SOURCES, default="continued.all.32677")
    parser.add_argument(
        "--replay", action="store_true", help="Compute all audio features at the endpoint"
    )
    args = parser.parse_args(argv)
    if args.mic and args.out is not None:
        parser.error("Recordings can only be saved with --file")
    args.mode = "hard"
    args.asr = "stream"
    return args


def converse(args, record):
    output = call.voice.calls.log_path(args)
    with serving(args) as (agent, source), call.voice.calls.speech_environment():
        summary = call.voice.run_call(args, record, agent, output, source)
    result = {
        "asr": args.asr,
        "current_turn_only": True,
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
