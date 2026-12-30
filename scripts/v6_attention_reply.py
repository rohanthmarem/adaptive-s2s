import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from inkling_duplex.tone_router import TONE_LABELS
from scripts import v6_tone_attention_parity as parity
from scripts import v6_tone_reply as tone

ROOT = Path(__file__).resolve().parents[1]
CONTROLS = ("audio", "neutral", "text")
PRECISION = os.environ.get("MLX_ENABLE_TF32")
PREDICTIONS = "7dc00d782882620853199f15d19320d6fee810882e92213f37481d64f63d6011"
CHECKPOINT = "0b9f682659ada1269e2b67e5ff0124a9d9b6165f3d6244bb17d284bb91154349"
SOURCES = (
    "scripts/v6_attention_reply.py",
    "scripts/v6_tone_reply.py",
    "scripts/v6_tone_attention_parity.py",
    "scripts/v6_tone_generate.py",
    "scripts/v6_tone_data.py",
    "scripts/v6_tone_listen.py",
    "scripts/v6_gated_stream.py",
    "scripts/v6_reply.py",
    "scripts/v6_turn_reply.py",
    "scripts/v6_reply_stream.py",
    "scripts/v6_audio_call.py",
    "scripts/v6_call.py",
    "scripts/local_gpu.py",
    "scripts/guard_spoken_reasoning.py",
    "scripts/decode_live_asr_assets.py",
    "scripts/decode_live_asr_gamma/pipeline.py",
    "src/inkling_duplex/apple_generation.py",
    "src/inkling_duplex/qwen_audio_runtime.py",
    "src/inkling_duplex/tone_attention_apple.py",
    "src/inkling_duplex/tone_reply.py",
    "src/inkling_duplex/tone_router.py",
    "src/inkling_duplex/turn_encoder.py",
    "src/inkling_duplex/phrase_delivery.py",
    "src/inkling_duplex/spoken_reply.py",
    "src/inkling_duplex/speech.py",
    "src/adaptive_s2s/gated_stream.py",
    "src/adaptive_s2s/tts.py",
)


def options(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate one isolated local P40 speech reply. No playback.",
        allow_abbrev=False,
    )
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("early", "delayed", "complete"), default="early")
    parser.add_argument("--control", choices=CONTROLS, default="audio")
    parser.add_argument("--replay", action="store_true", help="Run the gated listener after ASR")
    args = parser.parse_args(argv)
    if args.replay and args.control != "audio":
        parser.error("Only the audio control uses a listener")
    args.asr = "stream"
    return args


def fresh_process():
    if (
        PRECISION != "0"
        or os.environ.get("MLX_ENABLE_TF32") != "0"
        or any(name in sys.modules for name in ("mlx", "mlx.core", "mlx.nn", "mlx_lm"))
    ):
        raise RuntimeError("Launch a fresh process with MLX_ENABLE_TF32=0 before importing MLX")


def hard_cue(control, cue):
    if control == "text" and cue is None:
        return None
    if (
        control not in ("audio", "neutral")
        or isinstance(cue, bool)
        or not isinstance(cue, (int, np.integer))
        or not 0 <= cue < 4
        or (control == "neutral" and cue != 0)
    ):
        raise ValueError("P40 accepts only a hard tone code or the text bypass")
    return int(cue)


def pcm_sha256(samples):
    return hashlib.sha256(np.ascontiguousarray(samples, dtype="<f4")).hexdigest()


class AttentionReplies(tone.ToneReplies):
    def _cue(self, turn, record):
        record["input_pcm_sha256"] = pcm_sha256(turn.samples)
        code = hard_cue(self.control, super()._cue(turn, record))
        record["code"] = code
        return code

    def _consume(self, events, tokens, row, start, current, submit):
        def measured():
            for event in events:
                row.update(
                    decoder_active_s=event.active_s,
                    decoder_elapsed_s=event.elapsed_s,
                    decoder_setup_s=event.setup_s,
                )
                yield event

        return super()._consume(measured(), tokens, row, start, current, submit)


def committed(path):
    return parity._sha(parity._committed(Path(path)))


def authority():
    auth = parity._authority()
    identity = auth.identity("context")
    if identity["predictions"] != PREDICTIONS or identity["checkpoint"] != CHECKPOINT:
        raise ValueError("Expected the frozen P40 context run")
    if auth.receipt["source"] != {str(p): committed(p) for p in parity.report.SOURCES} or any(
        auth.header["files"][name] != committed(p) for name, p in parity.job.EXTRA.items()
    ):
        raise ValueError("Changed P40 training or reporting source")
    return auth


def language(*, load_decoder=None):
    from inkling_duplex import tone_attention_apple as apple
    from scripts import run_v6_tone as prior
    from scripts import v6_reply as reply
    from scripts import v6_reply_data as assets
    from scripts import v6_tone_data as data
    from scripts import v6_turn_reply as qwen

    auth = authority()
    plan = json.loads(parity._verified(parity.job.PLAN, auth.receipt["plan"]))
    baseline = parity._committed(prior.PRED)
    raw = parity._committed(data.INPUTS)
    inputs = json.loads(raw)
    if (
        parity._sha(baseline) != auth.receipt["baseline"]
        or parity._sha(raw) != json.loads(baseline)["files"][str(data.INPUTS)]
        or committed(data.PLAN) != inputs["pins"][str(data.PLAN)]
        or committed(data.census.DESIGN) != data.CFG["pins"][str(data.census.DESIGN)]
        or plan["backbone"] != assets.FROZEN
        or plan["backbone"] != data.CFG["backbone"]
        or tuple(plan["labels"]) != TONE_LABELS
        or inputs["tokenizer"] != assets.qd.vocabulary_pins()
        or inputs["tokenizer"]["config.json"] != auth.header["tokenizer"]["config.json"]
        or inputs["cap"] != parity.CAP
        or plan["dev"]["cap"] != parity.CAP
        or tuple(inputs["stops"]) != parity.STOPS
    ):
        raise ValueError("Unmatched P40 language, prompt or token specification")
    render, _, stops = assets.tokenizer()
    if tuple(stops) != parity.STOPS:
        raise ValueError("Unexpected Qwen stop tokens")
    pins = auth.identity("context") | {
        "plan": auth.receipt["plan"],
        "inputs": parity._sha(raw),
        "model": parity.MODEL,
        "weights": qwen.WEIGHTS,
        "tokenizer": inputs["tokenizer"],
    }
    apple.require_precision()
    load = reply.load_decoder if load_decoder is None else load_decoder
    decoder = load("mlx")
    state = parity.load_state("context", expected=CHECKPOINT)
    generator = apple.AttentionGenerator(decoder, state, mode="context")
    return generator, render, render.args[0], stops, data.census.CFG["system"], pins


def speech_assets(args):
    from scripts import v6_audio_call as call

    path = call.calls.RUNTIME.relative_to(ROOT)
    raw = parity._committed(path)
    record = json.loads(raw)
    pins = {
        "runtime": parity._sha(raw),
        "asr": committed("experiments/decode/live_asr/assets.json"),
        "synthesis": record["synthesis"],
    }
    if args.control == "audio":
        pins["listener"] = {
            name: committed(f"experiments/encoder_v6/{name}.json")
            for name in ("wf_stream_plan", "wf_readout_fit", "wf_adapted_check")
        }
    with call.calls.speech_environment():
        from adaptive_s2s import tts

        if (
            tts.CACHE != Path.home() / ".cache/adaptive-s2s/kokoro"
            or (call.calls.KOKORO / "contour.json").exists()
        ):
            raise ValueError("Expected the pinned Accelerate voice and isolated Kokoro cache")
        call.verify_assets(args, record)
    return record, pins


@contextmanager
def session(worker, args, *, decoder_context=None):
    from scripts import v6_reply_stream as stream

    with stream.lease("mlx"), ExitStack() as loaders:
        pins = {"source": {name: committed(name) for name in SOURCES}}
        record, speech = speech_assets(args)
        source = tone.TurnEncoder(tone.listen.load("gated")) if args.control == "audio" else None

        def checked_decoder(backend):
            decoder, pins["loader"] = loaders.enter_context(decoder_context(backend))
            return decoder

        options = {} if decoder_context is None else {"load_decoder": checked_decoder}
        generator, render, vocab, stops, system, attention = language(**options)
        pins.update(speech=speech, attention=attention)
        try:
            agent = AttentionReplies(
                worker, source, generator, render, vocab, stops, system,
                control=args.control, audit=True,
            )
            try:
                yield agent, None if args.replay else source, record, pins
            finally:
                agent.invalidate()
                agent.generator = None
        finally:
            generator.invalidate()
            del generator


@contextmanager
def serving(args, *, decoder_context=None):
    if args.control not in CONTROLS or (args.replay and args.control != "audio"):
        raise ValueError("Expected hard speech, neutral, or bypass control")
    fresh_process()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="p40") as worker:
        stack = ExitStack()
        try:
            context = session(worker, args, decoder_context=decoder_context)
            yield worker.submit(stack.enter_context, context).result()
        finally:
            worker.submit(stack.close).result()


def audio_record(wav, timing, request):
    import soundfile as sf

    delivery = timing["delivery"]
    if (
        request["status"] != "candidate"
        or request["limited"]
        or request["incomplete"]
        or delivery["cancelled"]
        or delivery["backpressure"]
        or delivery["first_nonzero_pcm_s"] is None
        or request["phrases"] != delivery["phrase_count"]
        or delivery["phrase_count"] != delivery["synth_count"]
    ):
        return None
    with sf.SoundFile(wav) as stream:
        if (
            stream.format != "WAV"
            or stream.subtype != "FLOAT"
            or stream.channels != 1
            or stream.samplerate != 24000
            or timing["rate"] != 24000
            or len(stream) != timing["samples"]
        ):
            raise ValueError("Unexpected synthesized WAV format or size")
        pcm = stream.read(dtype="float32")
    if len(pcm) != timing["samples"] or not np.isfinite(pcm).all() or not pcm.any():
        raise ValueError("Missing or invalid synthesized samples")
    return {"file": "reply.wav", "pcm_sha256": pcm_sha256(pcm)}


def render_file(args, *, decoder_context=None):
    from scripts import v6_call as calls

    args.out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    info = {
        "scope": "isolated_file",
        "delivery_origin": "after_recognition",
        "input_rate": 16000,
        "voice": "af_heart",
        "speed": 1.0,
        "mode": args.mode,
        "control": args.control,
        "cue": "bypass" if args.control == "text" else "hard",
        "encoder": "gated" if args.control == "audio" else None,
        "replay": args.replay,
        "mlx_tf32": False,
        "audio": None,
    }
    with TemporaryDirectory(dir=args.out) as staging:
        folder = Path(staging)
        try:
            session_context = serving(args, decoder_context=decoder_context)
            with session_context as (agent, source, record, pins), calls.speech_environment():
                info.update(pins=pins, requests=agent.measurements, startup_s=perf_counter() - start)
                timing, produced = tone.isolated(args, record, agent, source, folder)
                info["timing"] = timing
            (request,) = agent.measurements
            if produced:
                wav = folder / "reply.wav"
                audio = audio_record(wav, timing, request)
                if audio:
                    os.link(wav, args.out / "reply.wav")
                    info["audio"] = audio
        except BaseException as exc:
            info["error"] = type(exc).__name__
            raise
        finally:
            info["wall_s"] = perf_counter() - start
            tone.save(args.out / "model.json", info)
        if not info["audio"]:
            raise SystemExit("No complete spoken reply. See model.json for the request status.")
    return info


def main(argv=None, *, decoder_context=None):
    args = options(argv)
    fresh_process()
    args.file = args.file.expanduser().resolve(strict=True)
    if not args.file.is_file():
        raise ValueError("Expected a local recording")
    args.out = args.out.expanduser().absolute()
    if args.out.is_symlink() or args.out.exists():
        raise FileExistsError(args.out)
    if args.out.resolve().is_relative_to((ROOT / parity.job.WORK / "runs").resolve()):
        raise ValueError("Choose a directory outside the sealed P40 runs")
    os.chdir(ROOT)
    sys.path[:0] = [
        str(ROOT / p)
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
    result = render_file(args, decoder_context=decoder_context)
    print(json.dumps({"audio": str(args.out / "reply.wav"), "wall_s": result["wall_s"]}))


if __name__ == "__main__":
    main()
