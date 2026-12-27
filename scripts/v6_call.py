import argparse
import hashlib
import json
import os
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

from scripts import v6_call_host as host

RUNTIME = host.ROOT / "experiments/encoder_v6/spoken_runtime.json"
LISTENERS = Path("out/encoder_v6/gamma232_listeners")
HOME = Path("out/encoder_v6/speech_home")
KOKORO = Path("out/synthesis/accelerate")


def arguments(argv=None):
    cli = argparse.ArgumentParser(
        description="Run the local English v6 voice pipeline on Apple Silicon."
    )
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", type=Path, help="Replay a mono recording at its original pace")
    group.add_argument(
        "--mic", action="store_true", help="Talk using headphones. Press Ctrl-C to leave."
    )
    group.add_argument(
        "--check", action="store_true", help="Verify the local speech and language assets"
    )
    cli.add_argument(
        "--out", type=Path, help="New folder for the replay transcript and response WAV"
    )
    cli.add_argument("--policy", choices=["guarded", "separate"], default="guarded")
    cli.add_argument("--asr", choices=["stream", "batch"], default="stream")
    cli.add_argument(
        "--listeners", action="store_true", help="Use the experimental listener-trained readout"
    )
    cli.add_argument(
        "--attach", action="store_true", help="Reuse the matching local decoder on port 18094"
    )
    args = cli.parse_args(argv)
    if args.out and not args.file:
        cli.error("--out requires --file")
    if args.attach and args.check:
        cli.error("--attach requires --file or --mic")
    return args


def options(args, record):
    profiles = record["profiles"]
    name = ("literal_" if args.policy == "separate" else "") + args.asr
    settings = dict(profiles[name])
    if args.listeners:
        settings["affect_encoder"] = str(LISTENERS)
        settings["event_head"] = str(LISTENERS / "event_head.json")
    stream = {}
    if args.asr == "stream":
        stream = {
            "bundle": Path(settings["affect_encoder"]),
            "head_path": Path(profiles["batch"]["word_timing"]),
            "native_times": False,
        }
    return settings, stream


def verify(artifacts):
    for filename, expected in artifacts.items():
        path = Path(filename)
        with path.open("rb") as source:
            if sys.platform == "darwin" and path.suffix == ".gguf":
                import fcntl

                fcntl.fcntl(source.fileno(), fcntl.F_NOCACHE, 1)
            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(f"Changed model asset {filename}")


def check_assets(args, record):
    from inkling_decode import ADAPTER, Q2, SERVER

    spec = record["decoder"]
    if not SERVER.is_file():
        raise FileNotFoundError(SERVER)
    synthesis = dict(record["synthesis"])
    synthesis[HOME / ".cache/adaptive-s2s/kokoro/voices-v1.0.bin"] = synthesis.pop("voices")
    verify(record["assets"] | synthesis | {Q2: spec["sha256"], ADAPTER: spec["adapter"]["sha256"]})
    if args.listeners:
        receipt = json.loads(RUNTIME.with_name("rav_ratings_runtime.json").read_bytes())
        if (
            receipt["artifacts"]["ticks.onnx"]
            != record["assets"]["out/encoder_v6/gamma232/ticks.onnx"]
        ):
            raise ValueError("Incompatible listener graph")
        verify({LISTENERS / p: digest for p, digest in receipt["artifacts"].items()})
    if args.asr == "stream":
        from decode_live_asr_assets import verify as verify_moonshine

        verify_moonshine()
    from faster_whisper.utils import _MODELS

    from adaptive_s2s.asr import cached_model_path

    cached_model_path(_MODELS["base.en"])


def log_path(args):
    if not args.file:
        return None
    if args.out:
        folder = args.out
        folder.mkdir(parents=True, exist_ok=False)
    else:
        host.OUT.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="replay-", dir=host.OUT))
    return folder / "turns.json"


@contextmanager
def open_source(source):
    try:
        yield source
    finally:
        with ExitStack() as cleanup:
            for stream in getattr(source, "streams", ()):
                cleanup.callback(stream.close)


@contextmanager
def speech_environment():
    from guard_spoken_reasoning import environment

    original = os.environ.copy()
    local = environment() | {
        "HF_HOME": os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface")),
        "HOME": str(HOME.resolve()),
        "INKLING_KOKORO_CPU": str(KOKORO.resolve()),
    }
    changed = {k: v for k, v in local.items() if original.get(k) != v}
    os.environ.update(changed)
    try:
        yield
    finally:
        for key in changed:
            if key in original:
                os.environ[key] = original[key]
            else:
                os.environ.pop(key, None)


def converse(args, record):
    import httpx
    import numpy as np
    import torch
    from policy_spoken_run import URL, validate_launcher, validate_server

    from inkling_duplex.context_window import WindowedInkling
    from inkling_duplex.live import MicSource, wake_on_audio
    from scripts import v6_live as live

    torch.set_num_threads(1)
    decoder = record["decoder"]
    if URL != host.URL:
        raise ValueError("Decoder URL changed")
    validate_launcher(decoder)
    client = WindowedInkling(
        url=URL,
        context=decoder["n_ctx"],
        append_prefill=True,
        **{k: decoder[k] for k in ("slot", "max_tokens", "temperature", "lora")},
    )
    client.client.close()
    with httpx.Client(timeout=60, trust_env=False) as session:
        client.client = session
        validate_server(session, decoder)
        choices, stream = options(args, record)
        settings = live.Settings(**choices)
        source = live.FileSource(args.file, tail_s=16) if args.file else MicSource()
        voice = live.KokoroOnnxVoice(voice="af_heart", speed=1.0)
        recognizer = live.WhisperWordRecognizer(model_name="base.en", align_ctc=False)
        recognizer.words(np.zeros(16000, np.float32))
        voice.warm()
        analyzer = live.CausalProsodyAnalyzer.from_checkpoint(affect_path=settings.affect_encoder)
        parts = live.LiveComponents(
            recognizer, live.SileroStream(), live.StaticTurnEnd(), voice, client, prosody=analyzer
        )
        output = log_path(args)
        handoff = {"audio_handoff": wake_on_audio} if args.mic else {}
        with open_source(source):
            summary = live.converse(
                source, settings, URL, output, parts, **handoff, **live.streaming_arguments(stream)
            )
        print(json.dumps(summary["latency"], indent=2))
        if output:
            print(output, output.with_suffix(".wav"), sep="\n")
            if not summary["endpoint_to_audio_s"]:
                raise SystemExit("Replay ended without a spoken reply")


def main(argv=None):
    args = arguments(argv)
    if args.file:
        args.file = args.file.expanduser().resolve(strict=True)
        if not args.file.is_file():
            raise ValueError("Expected a file")
    if args.out:
        args.out = args.out.expanduser().absolute()
        if args.out.exists():
            raise FileExistsError(args.out)
    os.chdir(host.ROOT)
    sys.path[:0] = [str(host.ROOT / p) for p in ("src", "scripts", "out/e2v_study/lib")]
    from guard_spoken_reasoning import preflight

    record = json.loads(RUNTIME.read_bytes())
    with speech_environment():
        check_assets(args, record)
    if args.check:
        print("Local model and voice assets verified")
        return
    preflight()
    try:
        with host.decoder(args.attach), speech_environment():
            converse(args, record)
    except KeyboardInterrupt:
        print("Call stopped", flush=True)


if __name__ == "__main__":
    main()
