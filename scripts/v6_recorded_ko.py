import argparse
import gc
import json
import re
import time
import unicodedata
from importlib.metadata import version
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_turn_codes as wire

DESIGN = ps.RESULTS / "recorded_translation_plan.json"
PLAN = json.loads(DESIGN.read_bytes())
ASR = PLAN["asr"]
OUTPUT = PLAN["voice"]
DECODING = PLAN["generation"]
SAMPLES = 512
CACHE = Path.home() / ".cache/huggingface/hub"


def clean(text):
    if not isinstance(text, str):
        raise TypeError("Expected a transcription")
    normalized = unicodedata.normalize("NFC", text)
    return " ".join("".join(c for c in normalized if c.isalnum() or c.isspace()).split())


def validate_asr():
    folder = CACHE / ("models--" + ASR["model"].replace("/", "--")) / "snapshots" / ASR["revision"]
    if version(ASR["engine"]) != ASR["version"] or any(
        ps.digest(folder / name) != expected for name, expected in ASR["files"].items()
    ):
        raise ValueError("Unverified speech recognizer")
    return folder


def recognize(wave, folder):
    import mlx_whisper

    data = mlx_whisper.transcribe(wave, path_or_hf_repo=str(folder), **ASR["options"])
    return clean(data["text"])


def release_asr():
    import mlx.core as mx
    from mlx_whisper.transcribe import ModelHolder

    mx.synchronize()
    ModelHolder.model = None
    ModelHolder.model_path = None
    gc.collect()
    mx.clear_cache()


def read_turn(blob, stream, hear):
    signal, length, _ = audio.decode(blob)
    wave = signal[:length]
    packet, costs = wire.measure(stream, wave, SAMPLES)
    start = time.perf_counter()
    transcript = hear(wave)
    if clean(transcript) != transcript:
        raise ValueError("Non-normalized recognizer text")
    return {
        "packet": packet.hex(),
        "transcript": transcript,
        "audio_s": length / 16000,
        "encode_ms": costs[0],
        "pack_ms": costs[1],
        "asr_ms": 1000 * (time.perf_counter() - start),
    }


def voice():
    from inkling_duplex.speech import OUTPUT_RATE, KokoroOnnxVoice

    path = ps.RESULTS / "spoken_runtime.json"
    files = ps.checked(path, PLAN["pins"]["spoken_runtime"])["synthesis"]
    voices = Path("out/encoder_v6/speech_home/.cache/adaptive-s2s/kokoro/voices-v1.0.bin")
    if OUTPUT_RATE != OUTPUT["rate"] or any(
        ps.digest(voices if name == "voices" else Path(name)) != expected
        for name, expected in files.items()
    ):
        raise ValueError("Synthesis assets changed")
    return KokoroOnnxVoice(
        voice=OUTPUT["voice"],
        speed=OUTPUT["speed"],
        cpu_bundle=Path("out/synthesis/accelerate"),
        voices_path=voices,
    )


def spoken_text(result):
    text = result["text"].strip()
    if result["limited"] or not re.search("[A-Za-z]", text) or "<|" in text or "|>" in text:
        return ""
    return text


def synthesize(speaker, text):
    if not text:
        raise ValueError("Nothing to say")
    wave = speaker.synthesize(text)
    if wave.ndim != 1 or not len(wave) or not np.isfinite(wave).all() or np.abs(wave).max() < 1e-5:
        raise ValueError("Invalid synthesized audio")
    return np.clip(wave, -1.0, 1.0).astype(np.float32)


def render(path, wave):
    with path.open("xb") as handle:
        sf.write(handle, wave, OUTPUT["rate"], format="WAV", subtype="PCM_16")


class Translator:
    def __init__(self, sources):
        import torch
        from transformers import AutoTokenizer

        from scripts import v6_turn_reply as call

        torch.set_num_threads(2)
        self.prefix = {s: call.projector("translate", s) for s in sources}
        folder = call.snapshot()
        self.vocab = AutoTokenizer.from_pretrained(call.qd.TOKENIZER, local_files_only=True)
        self.lm = call.language(folder)

    def __call__(self, source, transcript, packet, control):
        from inkling_duplex.turn_language import PromptOverflow
        from scripts import v6_turn_reply as call

        if control not in call.CONTROLS:
            raise ValueError("Unknown translation strategy")
        prefix = self.prefix[source]
        prefix.codec.unpack(packet)
        if not transcript or len(transcript) > DECODING["max_text_chars"]:
            return {"text": "", "generated_count": 0, "limited": False, "reason": "asr"}
        try:
            prompts = call.prepare(self.vocab, prefix, packet, transcript, "translate", control)
        except PromptOverflow:
            return {"text": "", "generated_count": 0, "limited": False, "reason": "length"}
        return call.answer(self.lm, self.vocab, "translate", *prompts)


def interpret(blob, source):
    from scripts.local_gpu import acquire_gpu

    cfg = ps.read("qwen_inputs")
    codec = wire.reader(source, cfg)
    runtime, _ = wire.load_encoder()
    with acquire_gpu("Korean recorded speech recognition"):
        folder = validate_asr()
        try:
            turn = read_turn(blob, wire.TurnStream(runtime, codec), lambda x: recognize(x, folder))
        finally:
            release_asr()
    translation = Translator([source])
    result = translation(source, turn["transcript"], bytes.fromhex(turn["packet"]), "audio")
    del translation
    gc.collect()
    text = spoken_text(result)
    if not text:
        raise ValueError("No complete spoken translation for this turn")
    return turn, result, synthesize(voice(), text)


def main():
    parser = argparse.ArgumentParser(
        description="Translate a recorded Korean utterance into spoken English"
    )
    parser.add_argument("file", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New local directory")
    parser.add_argument(
        "--source",
        choices=ps.SPEAKERS,
        required=True,
        help="Training reader of the experimental bridge",
    )
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    turn, result, pcm = interpret(args.file.read_bytes(), args.source)
    args.out.mkdir(parents=True, exist_ok=False)
    render(args.out / "english.wav", pcm)
    (args.out / "turn.bin").write_bytes(bytes.fromhex(turn.pop("packet")))
    record = {"training_reader": args.source, "input": turn, "translation": result}
    ps.write_json(args.out / "translation.json", record)
    print(json.dumps(record, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
