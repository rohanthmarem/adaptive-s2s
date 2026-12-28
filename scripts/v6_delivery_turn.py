import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts import v6_delivery_data as data
from scripts import v6_delivery_features as features
from scripts import v6_delivery_probe as probe
from scripts import v6_delivery_report as report
from scripts import v6_reply as reply
from scripts.local_gpu import acquire_gpu

MODES = ("audio", "hard", "randomized", "uniform", "text")
PRIMARY = data.PLAN["primary"]["comparison"][0]


def acoustic_models(name):
    receipt = data.read("probes")
    if receipt["provenance"] != probe.settings("development"):
        raise ValueError("Delivery feature implementation changed")
    return probe.classifier(name, receipt), probe.restore(name)


def listen(name):
    from adaptive_s2s.causal_prosody import extract_causal_frames

    classifier, network = acoustic_models(name)

    def posterior(wave):
        x = features.batch_frames(wave, extract_causal_frames)
        source = {"frames": x, "ticks": np.array([len(x) // 4], dtype=np.int32)}
        return probe.probabilities(classifier, probe.features(name, source, network))[0]

    return posterior


def weights_for(wave, mode, estimate):
    if mode not in MODES:
        raise ValueError("Unsupported delivery control")
    if mode == "text":
        return None
    if mode == "uniform":
        return np.ones(probe.K) / probe.K
    q = estimate(wave)
    if (
        q.shape != (probe.K,)
        or not np.isfinite(q).all()
        or (q < 0).any()
        or not np.isclose(q.sum(), 1.0, rtol=0, atol=1e-8)
    ):
        raise ValueError("Malformed delivery probabilities")
    return np.eye(probe.K)[q.argmax()] if mode == "hard" else q


@torch.inference_mode()
def decide(wave, text, mode, estimate, tables, render, vocab, stops, model):
    reply.validate_wave(wave)
    text = reply.plain(text)
    start = perf_counter()
    weights = weights_for(wave, mode, estimate)
    seconds = perf_counter() - start
    count = 0 if weights is None else data.TABLE["tokens"]
    prompt = data.token_prompt(render, text, count)
    if len(prompt) > data.TRAINING["max_prompt"]:
        raise reply.InvalidTurn("Speech turn exceeds the registered prompt limit")
    kwargs = {}
    if weights is not None:
        bridge = tables["randomized" if mode == "randomized" else "requested"]
        kwargs = {"bridge": bridge, "slots": torch.from_numpy(weights[None].astype(np.float32))}
    ids, first, total = model.generate(
        torch.tensor([prompt]),
        data.FROZEN["pad"],
        stops,
        data.PLAN["decoding"]["max_new_tokens"],
        **kwargs,
    )
    return reply.decode(vocab, ids, stops) | {
        "mode": mode,
        "transcript": text,
        "input_samples": len(wave),
        "encoder_seconds": seconds,
        "ignored_tail_samples": len(wave) % features.STEP if mode not in ("text", "uniform") else 0,
        "slots": count,
        "weights": weights.tolist() if weights is not None else None,
        "first_token_seconds": first,
        "forward_seconds": total,
    }


def language_assets():
    from transformers import AutoTokenizer

    render, _, stops = data.reply.tokenizer()
    language = data.read("language")
    if (
        language["stops"] != stops
        or language["tokenizer"] != data.reply.qd.vocabulary_pins()
        or language["dependencies"] != data.dependencies()
    ):
        raise ValueError("Unverified generation vocabulary or settings")
    vocab = AutoTokenizer.from_pretrained(data.reply.qd.TOKENIZER, local_files_only=True)
    return render, vocab, stops


def respond(wave, text, mode, encoder):
    render, vocab, stops = language_assets()
    acoustic = mode not in ("text", "uniform")
    estimate = listen(encoder) if acoustic else None
    banks = report.tables() if mode != "text" else {}
    with acquire_gpu("v6 delivery turn"):
        model = reply.load_decoder("mlx")
        try:
            result = decide(wave, text, mode, estimate, banks, render, vocab, stops, model)
        finally:
            del model
            gc.collect()
    return result | {"encoder": encoder if acoustic else None}


def run(path, directory, mode, encoder, given=None):
    from scripts import v6_recorded_ko as speech

    start = perf_counter()
    wave = reply.recording(path)
    directory.mkdir(parents=True, exist_ok=False)
    text = reply.transcript(wave, given)
    result = respond(wave, text, mode, encoder)
    result["source"] = "base.en" if given is None else "provided"
    if result["speakable"]:
        audio = speech.synthesize(speech.voice(), result["text"])
        speech.render(directory / "reply.wav", audio)
        result.update(samples=len(audio), rate=speech.OUTPUT["rate"])
    result["wall_seconds"] = perf_counter() - start
    data.ps.write_json(directory / "reply.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, default="audio")
    parser.add_argument("--encoder", choices=probe.MODELS, default=PRIMARY)
    parser.add_argument("--transcript")
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.file, args.out, args.mode, args.encoder, args.transcript), ensure_ascii=False
        )
    )
