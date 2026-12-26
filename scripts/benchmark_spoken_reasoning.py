from __future__ import annotations

import argparse
import json
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from spoken_reasoning import (
    ASR_REVISION, ASR_WEIGHTS, GRAPH, KERNELS, NOISE_FIR, OUT, PROTOCOL, ROOT, SEED, VOICES,
    digest, encode, frozen, sha, write_json,
)

RATE = 16000
STAGES = ("render-calibration", "recognize-calibration", "render-held", "recognize-held")


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_lines(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".part")
    with temp.open("w") as stream:
        for item in rows:
            print(encode(item), file=stream)
    temp.replace(path)


def dataset_path(split):
    return OUT / ("dataset.jsonl" if split == "held" else "calibration/dataset.jsonl")


def transcript_path(split):
    return OUT / split / "asr.jsonl"


def runtime(split, role):
    versions = ["numpy", "soundfile", "soxr"]
    sources = ["inkling_duplex/speech.py"]
    if role == "recognize":
        versions += ["faster-whisper", "ctranslate2", "tokenizers"]
        sources.append("adaptive_s2s/asr.py")
    else:
        versions += ["kokoro-onnx", "onnxruntime"]
        sources += ["adaptive_s2s/tts.py", "adaptive_s2s/config.py"]
    details = dict(
        packages={name: version(name) for name in versions}, python=platform.python_version(),
        platform=platform.platform(), source={name: digest(ROOT / "src" / name) for name in sources},
        protocol=digest(PROTOCOL), runner=digest(Path(__file__)),
    )
    file = OUT / split / f"{role}.json"
    if file.exists() and json.loads(file.read_text()) != details:
        raise ValueError(f"Refusing to mix environments in {file}")
    write_json(file, details)


def require_digest(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Unexpected SHA256 for {path}")


def synthesis():
    import onnxruntime as ort

    from adaptive_s2s.tts import CACHE
    from inkling_duplex.speech import KokoroOnnxVoice

    bundle = ROOT / "out/synthesis/accelerate"
    require_digest(bundle / "kokoro.onnx", GRAPH)
    require_digest(bundle / "synthesis.dylib", KERNELS)
    require_digest(CACHE / "voices-v1.0.bin", VOICES)
    if (bundle / "contour.json").exists():
        raise ValueError("This study fixes rate on the unmodified Accelerate voice")
    ort.set_seed(SEED)
    voice = KokoroOnnxVoice(cpu_threads=1, cpu_bundle=bundle)
    session = voice.tts._load().sess
    if session.get_providers() != ["CPUExecutionProvider"] or session.get_session_options().intra_op_num_threads != 1:
        raise RuntimeError("Kokoro must use the single-threaded CPU session")
    return voice


def recognition():
    from faster_whisper import WhisperModel
    from huggingface_hub.constants import HF_HUB_CACHE
    from inkling_duplex.speech import WhisperWordRecognizer

    path = Path(HF_HUB_CACHE) / "models--Systran--faster-whisper-base.en" / "snapshots" / ASR_REVISION
    require_digest(path / "model.bin", ASR_WEIGHTS)
    for name in ("config.json", "tokenizer.json", "vocabulary.txt"):
        if not (path / name).is_file():
            raise FileNotFoundError(path / name)
    recognizer = WhisperWordRecognizer("base.en", align_ctc=False)
    recognizer.asr._model = WhisperModel(
        str(path), device="cpu", compute_type="int8", cpu_threads=1, num_workers=1, local_files_only=True,
    )
    return recognizer.asr


def rms(values):
    import numpy as np

    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def perturb(clean, target_db, seed):
    import numpy as np

    noise = np.random.default_rng(seed).standard_normal(len(clean))
    filtered = np.convolve(noise, NOISE_FIR, mode="same")
    mixed = (clean + filtered * (rms(clean) / rms(filtered)) * 10 ** (-target_db / 20)).astype(np.float32)
    actual = float(20 * np.log10(rms(clean) / rms(mixed - clean)))
    if abs(actual - target_db) > 1e-4:
        raise ValueError("Incorrect full-utterance signal to noise ratio")
    return mixed, actual


def check_pcm(samples):
    import numpy as np

    if samples.ndim != 1 or samples.dtype != np.float32 or len(samples) < RATE // 10:
        raise ValueError("Expected mono float32 samples of at least 100 ms")
    if not np.isfinite(samples).all() or not np.any(samples):
        raise ValueError("Nonfinite or silent signal")


def save_audio(row, samples):
    import numpy as np
    import soundfile as sf

    check_pcm(samples)
    path = OUT / row["audio"]
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_suffix(".part")
    sf.write(temporary, samples, RATE, format="WAV", subtype="FLOAT")
    temporary.replace(path)
    return dict(
        id=row["id"], path=str(path), sample_rate=RATE, samples=len(samples), duration_s=len(samples) / RATE,
        peak=float(np.abs(samples).max()), rms=rms(samples), over_unit=int(np.sum(np.abs(samples) > 1)),
        audio_sha256=digest(path), pcm_sha256=sha(samples.tobytes()),
    )


def load_audio(row):
    import soundfile as sf

    path = OUT / row["audio"]
    if row["path"] != str(path):
        raise ValueError("Audio path mismatch")
    require_digest(path, row["audio_sha256"])
    data, rate = sf.read(path, dtype="float32")
    check_pcm(data)
    if rate != RATE or len(data) != row["samples"] or sha(data.tobytes()) != row["pcm_sha256"]:
        raise ValueError("PCM differs from the registered waveform")
    return data


def render(row, voice, parents):
    from inkling_duplex.speech import OUTPUT_RATE, to_rate

    snr = clean_hash = clean_id = None
    voice.voice = row["voice"]
    speed = voice.tts.engine_speed(row["rate"], voice.voice)
    if row["snr_db"] is not None:
        clean_id = f"{row['key']}-{voice.voice}-spoken"
        source = parents[clean_id]
        clean_hash = source["pcm_sha256"]
        samples, snr = perturb(load_audio(source), row["snr_db"], row["noise_seed"])
    else:
        raw = voice.synthesize(row["input_text"], SimpleNamespace(speed=row["rate"]))
        samples = to_rate(raw, OUTPUT_RATE, RATE)
    return save_audio(row, samples) | dict(
        engine_speed=speed, measured_snr_db=snr, clean_pcm_sha256=clean_hash, clean_id=clean_id,
        corpus="synthetic_spoken_reasoning", speaker=voice.voice, rank_probe=None, sentence_code=row["id"],
    )


def transcribe(row, recognizer):
    result = recognizer.transcribe(load_audio(row))
    words = [
        dict(text=w.text, prob=float(w.prob), start=float(w.start), end=float(w.end))
        for w in result.words if w.text.strip()
    ]
    heard = " ".join(w["text"] for w in words).strip() or result.text.strip()
    return dict(
        id=row["id"], pcm_sha256=row["pcm_sha256"], heard=heard, segment=result.text, words=words,
    )


def merge(fixed, extra):
    if any(fixed[k] != extra[k] for k in extra.keys() & fixed.keys()):
        raise ValueError("Inconsistent row identity or content")
    return fixed | extra


def match_order(reference, records):
    if [r["id"] for r in records] != [r["id"] for r in reference]:
        raise ValueError("Rows missing, duplicated or out of order")
    return [merge(a, b) for a, b in zip(reference, records, strict=True)]


def registered(split):
    return [json.loads(encode(r)) for r in frozen() if r["split"] == split]


def dataset(split):
    return match_order(registered(split), read_lines(dataset_path(split)))


def results(split):
    return match_order(dataset(split), read_lines(transcript_path(split)))


def worker(stage):
    role, split = stage.split("-")
    if split == "held":
        from summarize_spoken_reasoning import calibrated

        calibrated()
    runtime(split, role)
    synthesize = role == "render"
    rows = registered(split) if synthesize else dataset(split)
    model = None
    output = {}
    start = time.perf_counter()
    for index, row in enumerate(rows, 1):
        path = OUT / split / role / (row["id"] + ".json")
        if path.exists():
            item = json.loads(path.read_text())
            load_audio(merge(row, item))
        else:
            if model is None:
                model = synthesis() if synthesize else recognition()
                print(stage, "loading at", index, flush=True)
            item = render(row, model, output) if synthesize else transcribe(row, model)
            write_json(path, item)
        output[row["id"]] = merge(row, item) if synthesize else item
        if index % 50 == 0 or index == len(rows):
            print(stage, index, "of", len(rows), round(time.perf_counter() - start, 2), "s", flush=True)
    target = dataset_path(split) if synthesize else transcript_path(split)
    write_lines(target, output.values())
    print(target, digest(target), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate or recognize a frozen split under a CPU and memory guard")
    parser.add_argument("stage", choices=STAGES)
    stage = parser.parse_args().stage
    if os.environ.get("SPOKEN_REASONING_PARENT") == str(os.getppid()):
        worker(stage)
    else:
        from guard_spoken_reasoning import guarded

        guarded(stage)
