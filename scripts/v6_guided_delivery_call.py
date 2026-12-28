import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from time import perf_counter

from scripts import v6_delivery_call as call
from scripts import v6_delivery_pool_call as app


def arguments(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--direct", action="store_true")
    mode, rest = parser.parse_known_args(argv)
    args = app.arguments(rest)
    args.decoder = "direct" if mode.direct else "steered"
    return args


def verify():
    from scripts import v6_delivery_guidance as guide

    plan = guide.data.ps.committed(guide.PLAN)
    pilot = guide.data.read("guidance_dev")
    if (
        guide.SPEC != guide.data.ps.checked(guide.PLAN, plan)
        or pilot["plan"] != plan
        or pilot["sources"] != guide.data.pins((*guide.CODE, "scripts/v6_guidance_dev.py"))
        or pilot["counters"]["neutral"] != 12
        or pilot["counters"]["reproduced"] != 12
        or not 0 <= pilot["max_abs"] <= 1e-4
        or guide.CFG["max_new"] != guide.infer.LIMIT
        or guide.CFG["stops"] != guide.data.PLAN["decoding"]["stopping"]
    ):
        raise ValueError("Unverified delivery guidance")


def complete(wave, text, decoder, resources):
    import torch

    from scripts import v6_delivery_guidance as guide
    from scripts import v6_delivery_turn as turn

    if decoder not in ("direct", "steered"):
        raise ValueError("Unknown delivery decoder")
    call.reply.validate_wave(wave)
    text = call.reply.plain(text)
    start = perf_counter()
    stream, origin = resources.source.take(wave, text)
    with torch.inference_mode():
        weights = turn.weights_for(wave, "hard", lambda _: resources.estimate(stream))
        cost = perf_counter() - start
        try:
            cases, rows = guide.schedule([text], resources.render)
        except ValueError as exc:
            if str(exc) != "Oversized spoken reply input":
                raise
            raise call.reply.InvalidTurn(str(exc)) from exc
        case = cases[rows[0][decoder][int(weights.argmax())]]
        output = guide.generate(
            resources.model, resources.banks["requested"], resources.stops, case
        )
    guide.validate(output, resources.stops)
    return call.reply.decode(resources.vocab, output["tokens"], resources.stops) | {
        "backend": "mlx",
        "control": decoder,
        "tick_source": origin,
        "bridge_sha": resources.fingerprint,
        "audio_tokens": guide.data.TABLE["tokens"] if "audio" in case else 0,
        "encoder_seconds": cost,
        "first_token_seconds": output["first"],
        "forward_seconds": output["elapsed"],
    }


@contextmanager
def serving(args):
    def setup(stack):
        verify()
        resources = stack.enter_context(call.session(args))
        classifier, fingerprint = app.readout(args.encoder)
        resources.estimate = lambda stream: app.estimate(stream, classifier)

        def reply(wave, text, previous):
            return complete(wave, text, args.decoder, resources) | {
                "arm": args.encoder + ".pooled",
                "readout_sha": fingerprint,
            }

        return reply, None if args.replay else resources.source

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="guided-delivery") as worker:
        stack = ExitStack()
        try:
            reply_fn, source = worker.submit(setup, stack).result()
            yield call.voice.VoiceReplies(worker, reply_fn, None), source
        finally:
            worker.submit(stack.close).result()


def converse(args, record):
    output = call.voice.calls.log_path(args)
    with serving(args) as (agent, source), call.voice.calls.speech_environment():
        summary = call.voice.run_call(args, record, agent, output, source)
    result = {
        "asr": args.asr,
        "decoder": args.decoder,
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
    import mlx.core as mx

    mx.set_cache_limit(64 * 1024**2)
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
