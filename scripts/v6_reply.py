import argparse
import gc
import json
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf

from scripts import run_v6_reply as runner
from scripts import v6_prosem as ps
from scripts import v6_reply_corpus as corpus
from scripts import v6_reply_data as data

PLAN = corpus.PLAN
MODES = ("audio", "zero", "text")
SYSTEM = (
    "You are a warm, natural voice assistant. Listen closely to both the speaker's words "
    "and how they sound. Explicit words always override delivery cues. Never label emotions "
    "or sound patronizing. If the speaker asks for a personal or private detail you do not "
    "have, say so naturally without guessing. Reply in one or two short spoken sentences."
)
MARKERS = ("<|", "|>", "<think>", "</think>", "__PHASE6_AUDIO_SLOT__")


class InvalidTurn(ValueError):
    pass


def validate_wave(wave):
    if (
        wave.ndim != 1
        or not 1280 <= len(wave) <= 16000 * 30
        or not np.isfinite(wave).all()
        or np.max(np.abs(wave)) < 1e-5
    ):
        raise InvalidTurn("Expected 80 ms to 30 s of finite 16 kHz mono speech")


def recording(path):
    with sf.SoundFile(path) as stream:
        if (
            stream.samplerate != 16000
            or stream.channels != 1
            or not 1280 <= len(stream) <= 16000 * 30
        ):
            raise ValueError("Provide one 16 kHz mono turn between 80 ms and 30 s")
        samples = stream.read(dtype="float32")
    validate_wave(samples)
    return samples


def recognize(wave):
    from inkling_duplex.speech import WhisperWordRecognizer

    return WhisperWordRecognizer(model_name="base.en", align_ctc=False).transcribe(wave)


def plain(value):
    if not isinstance(value, str) or not value.strip() or any(k in value for k in MARKERS):
        raise InvalidTurn("Expected nonempty text without reserved control tokens")
    return value.strip()


def transcript(wave, given):
    return plain(recognize(wave) if given is None else given)


def prepare(render, text, previous, bridge, slots, mode):
    import torch

    from inkling_duplex.timed_bridge import validate_mask

    if mode not in MODES:
        raise ValueError("Unknown reply control")
    if mode == "text":
        count, bridge, slots = 0, None, None
    else:
        if len(slots) != 1 or not validate_mask(slots).all() or bridge is None:
            raise ValueError("Expected one unpadded acoustic prefix")
        count = slots.shape[1]
    history = [] if previous is None else [{"role": "assistant", "text": plain(previous)}]
    ids = render(
        system_prompt=SYSTEM, history=history, user_text=plain(text), num_audio_tokens=count
    )
    if not ids or len(ids) > PLAN["training"]["max_prompt"]:
        raise InvalidTurn("Empty prompt or maximum context exceeded")
    if ids.count(PLAN["frozen"]["audio_start_pad_end"][1]) != count:
        raise ValueError("Mismatched audio token count")
    return torch.tensor([ids]), {"bridge": bridge, "slots": slots, "zero": mode == "zero"}


def decode(vocab, tokens, stops):
    limited = not tokens or tokens[-1] not in stops
    ids = tokens if limited else tokens[:-1]
    text = vocab.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False).strip()
    speakable = (
        not limited
        and not set(ids).intersection(vocab.all_special_ids)
        and any(c.isalpha() for c in text)
        and not any(k in text for k in MARKERS)
    )
    return {
        "text": text,
        "generated_count": len(tokens),
        "limited": limited,
        "speakable": speakable,
    }


def load_encoder(arm, stamp):
    from scripts.v6_detroit_cache import restore

    values, _ = PLAN["arms"][arm]
    base = "small" if values == "fixed" else values
    model, sha = restore(base)
    if sha != stamp["encoders"][base]:
        raise ValueError("Changed speech encoder")
    return partial(chunks, model=model, base=base, arm=arm)


def chunks(wave, *, model, base, arm):
    import torch

    values, method = PLAN["arms"][arm]
    batch = data.frames.acoustics([wave[: len(wave) // 1280 * 1280]])
    h = data.frames.encode(model, batch, PLAN["widths"][base])
    x = data.equal_time(h, batch["length"]) if values == "fixed" else data.pack(h, batch)
    if method == "timing":
        x[:, :, :-4] = 0
    return torch.from_numpy(x)


def streaming_slots(ticks, samples):
    import torch

    n = samples // 1280
    if ticks.hidden.shape != (n, PLAN["widths"]["small"]) or any(
        a.shape != (n,) for a in (ticks.energy, ticks.quality)
    ):
        raise ValueError("Alignment ticks have the wrong width or duration")
    arrays = [a.detach().cpu().numpy() for a in (ticks.hidden, ticks.energy, ticks.quality)]
    if any(a.dtype != np.float32 or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Expected finite float32 alignment ticks")
    hidden, energy, quality = arrays
    batch = {"length": np.array([n]), "energy": energy, "quality": quality}
    return torch.from_numpy(data.pack(hidden, batch))


def bridge_path(study, arm, record):
    name = arm + ".pt"
    if (
        record["study"] != study
        or arm not in PLAN["studies"][study]
        or record["inputs"] != ps.committed(corpus.receipt("inputs"))
        or record["plan"] != ps.committed(corpus.DESIGN)
        or arm not in record["arms"]
    ):
        raise ValueError("Wrong reply training inputs")
    path = runner.result(study, record["job"]) / name
    if ps.digest(path) != record["outputs"][name]:
        raise ValueError("Changed reply bridge")
    return path


def load_decoder(backend):
    from scripts import v6_turn_reply as call

    if backend == "mlx":
        from inkling_duplex.apple_generation import AppleDecoder

        weights = [k for k in call.WEIGHTS if k.endswith(".safetensors")]
        return AppleDecoder.load(call.snapshot(), weights)
    if backend == "torch":
        return call.language(call.snapshot())
    raise ValueError("Unknown generation backend")


def generate(model, prompt, features, stops, backend):
    from inkling_duplex.acoustic_generation import greedy_tokens

    pad = PLAN["frozen"]["pad"]
    limit = PLAN["decoding"]["max_new_tokens"]
    if backend == "mlx":
        tokens, first, total = model.generate(prompt, pad, stops, limit, **features)
        return tokens, {"forward_seconds": total, "first_token_seconds": first}
    start = perf_counter()
    output, used = greedy_tokens(model, prompt, pad, stops, limit, **features)
    return output[0, : used.item()].tolist(), {"forward_seconds": perf_counter() - start}


@contextmanager
def session(arm, mode, backend, *, shared=None, capture=None):
    from scripts.local_gpu import acquire_gpu

    if arm not in PLAN["arms"] or mode not in MODES or backend not in ("torch", "mlx"):
        raise ValueError("Unknown reply settings")
    import torch
    from transformers import AutoTokenizer

    from inkling_duplex.qwen_audio_bridge import resolve_audio_token_ids
    from inkling_duplex.qwen_audio_runtime import render_audio_prompt
    from inkling_duplex.timed_bridge import TimedBridge

    if shared is not None and (arm != "paired" or mode != "audio"):
        raise ValueError("Shared ticks require the paired small audio bridge")
    stamp = corpus.read("inputs")
    if (
        stamp["tokenizer"] != data.qd.vocabulary_pins()
        or stamp["dependencies"] != data.dependencies()
    ):
        raise ValueError("Changed speech representation or vocabulary")
    cfg = PLAN["frozen"]
    if any(cfg[k] != data.qd.CFG[k] for k in ("model", "revision")):
        raise ValueError("Incorrect frozen LM")
    vocab = AutoTokenizer.from_pretrained(data.qd.TOKENIZER, local_files_only=True)
    markers = resolve_audio_token_ids(vocab)
    stops = [vocab.convert_tokens_to_ids(tag) for tag in PLAN["decoding"]["stopping"]]
    if (
        list(markers) != cfg["audio_start_pad_end"]
        or stops != stamp["stops"]
        or vocab.pad_token_id != cfg["pad"]
    ):
        raise ValueError("Incorrect audio or stopping tokens")
    render = partial(render_audio_prompt, vocab, audio_ids=markers)
    encode = bridge = None
    checkpoint = None
    if mode != "text":
        study = next(s for s, arms in PLAN["studies"].items() if arm in arms)
        record = corpus.read(study + "_predictions")
        path = bridge_path(study, arm, record)
        checkpoint = record["outputs"][arm + ".pt"]
        bridge = TimedBridge.restore(torch.load(path, weights_only=True, map_location="cpu"))
        if shared is None:
            encode = load_encoder(arm, stamp)
        else:
            path = ps.RESULTS / "audio_call_plan.json"
            if stamp["encoders"]["small"] != ps.checked(path, ps.committed(path))["encoder"]:
                raise ValueError("Shared ticks require the registered encoder")
        if bridge.cfg.pad != markers[1]:
            raise ValueError("Mismatch between training and runtime audio marker")

    @torch.inference_mode()
    def complete(wave, text, previous):
        if model is None:
            raise RuntimeError("Reply session is closed")
        validate_wave(wave)
        plain(text)
        if previous is not None:
            plain(previous)
        began = perf_counter()
        if shared is not None:
            ticks, route = shared.read(wave, text)
            slots = streaming_slots(ticks, len(wave))
        else:
            slots = encode(wave) if encode is not None else None
            route = "endpoint" if encode is not None else "text"
        encode_seconds = perf_counter() - began
        if slots is not None and slots.shape[-1] != bridge.cfg.width:
            raise ValueError("Mismatch between training and runtime audio slots")
        prompt, features = prepare(render, text, previous, bridge, slots, mode)
        ids, times = generate(model, prompt, features, stops, backend)
        if capture is not None:
            capture(wave, prompt, slots, ids)
        return (
            decode(vocab, ids, stops)
            | times
            | {
                "backend": backend,
                "tick_source": route,
                "encoder_seconds": encode_seconds,
                "arm": arm if mode != "text" else None,
                "control": mode,
                "bridge_sha": checkpoint,
                "audio_tokens": slots.shape[1] if slots is not None else 0,
                "prompt_tokens": prompt.shape[1],
            }
        )

    lease = acquire_gpu("v6 acoustic reply") if backend == "mlx" else nullcontext()
    with lease:
        model = load_decoder(backend)
        try:
            yield complete
        finally:
            model = None


def respond(wave, text, previous, arm, mode, backend="torch"):
    with session(arm, mode, backend) as complete:
        return complete(wave, text, previous)


def run(path, directory, previous=None, given=None, arm="paired", mode="audio", backend="torch"):
    from scripts import v6_recorded_ko as speech

    start = perf_counter()
    wave = recording(path)
    directory.mkdir(parents=True, exist_ok=False)
    text = transcript(wave, given)
    result = respond(wave, text, previous, arm, mode, backend)
    gc.collect()
    result.update(
        transcript=text,
        source="base.en" if given is None else "provided",
        input_samples=len(wave),
        ignored_tail_samples=len(wave) % 1280 if mode != "text" else 0,
    )
    if result["speakable"]:
        audio = speech.synthesize(speech.voice(), result["text"])
        speech.render(directory / "reply.wav", audio)
        result.update(samples=len(audio), rate=speech.OUTPUT["rate"])
    result["wall_seconds"] = perf_counter() - start
    ps.write_json(directory / "reply.json", result)
    return result


def main():
    import torch

    parser = argparse.ArgumentParser(
        description="Reply to one recorded English turn using a learned prefix"
    )
    parser.add_argument("file", type=Path, help="16 kHz mono recording")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New directory for reply.json and any complete spoken reply",
    )
    parser.add_argument("--previous", help="Immediately preceding assistant turn")
    parser.add_argument(
        "--transcript", help="Use a supplied transcript in place of local speech recognition"
    )
    parser.add_argument("--arm", choices=PLAN["arms"], default="paired")
    parser.add_argument("--control", choices=MODES, default="audio")
    parser.add_argument(
        "--backend",
        choices=("torch", "mlx"),
        default="torch",
        help="Use the CPU reference or the Apple Silicon MLX decoder",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = run(
        args.file, args.out, args.previous, args.transcript, args.arm, args.control, args.backend
    )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
