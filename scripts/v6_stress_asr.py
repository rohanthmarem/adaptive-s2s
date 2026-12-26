import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from adaptive_s2s.asr import WhisperASR, cached_model_path
from adaptive_s2s.types import Transcript, Word

ROOT = Path("out/stress_understanding")
EXPRESSO = Path("out/encoder_v6/expresso")
PROTOCOL = Path("experiments/encoder_v6/stress_protocol.json")
RATE = 16000


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def clips(source):
    spec = json.loads(PROTOCOL.read_text())[source]
    if source == "stress":
        path = ROOT / "manifest.jsonl"
        if digest(path) != spec["manifest"]:
            raise ValueError("Changed evaluation cohort")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if not all(set(r) == {"id", "path", "sha256"} for r in rows):
            raise ValueError("Expected only opaque identifiers and inputs")
    else:
        path = EXPRESSO / "sources.json"
        if digest(path) != spec["manifest"]:
            raise ValueError("Changed source speech")
        rows = [{"id": r["id"], "path": str(EXPRESSO / "clips" / (r["id"] + ".wav")), "sha256": r["sha"]}
                for r in json.loads(path.read_text()) if r["split"] == "benchmark"]
    if len(rows) != spec["count"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Incomplete audio set")
    return rows


def audio(record):
    path = Path(record["path"])
    if digest(path) != record["sha256"]:
        raise ValueError("Input changed")
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = np.ascontiguousarray(samples.mean(1))
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Invalid recording")
    return audio if rate == RATE else soxr.resample(audio, rate, RATE)


def target(folder, record):
    return folder / (record["sha256"] + ".json")


def signature(clip):
    return {"audio": clip["sha256"], "method": digest(Path(__file__)),
            "model": json.loads(PROTOCOL.read_text())["whisper"]}


def transcribe(clip, engine, folder):
    path = target(folder, clip)
    stamp = signature(clip)
    if path.is_file() and json.loads(path.read_text())["signature"] == stamp:
        return
    wave = audio(clip)
    start = time.perf_counter()
    result = engine.transcribe(wave)
    elapsed = time.perf_counter() - start
    item = {"signature": stamp, "recognized": asdict(result), "seconds": elapsed, "audio": len(wave) / RATE}
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(item, allow_nan=False))
    temp.replace(path)


def read(folder, record):
    row = json.loads(target(folder, record).read_text())
    if row["signature"] != signature(record):
        raise ValueError("Stale recognition")
    data = row["recognized"]
    return Transcript(**{**data, "words": [Word(**w) for w in data["words"]]})


def run(source):
    from faster_whisper import WhisperModel
    from faster_whisper.utils import _MODELS

    items = clips(source)
    engine = WhisperASR("base.en")
    folder = Path(cached_model_path(_MODELS[engine.model_name]))
    if digest(folder / "model.bin") != json.loads(PROTOCOL.read_text())["whisper"]:
        raise ValueError("Changed ASR weights")
    engine._model = WhisperModel(str(folder), device="cpu", compute_type="int8", cpu_threads=1, local_files_only=True)
    out = ROOT / "asr" / source
    out.mkdir(exist_ok=True, parents=True)
    for index, row in enumerate(items, 1):
        transcribe(row, engine, out)
        if index % 25 == 0 or index == len(items):
            print(source, index, flush=True)
    print("words", sum(len(read(out, r).words) for r in items), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source", choices=["stress", "expresso"])
    run(cli.parse_args().source)
