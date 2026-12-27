import argparse
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import time
from dataclasses import asdict
from pathlib import Path

from policy_spoken_data import (
    BASE, DATA, PANEL, PROTOCOL, REGIONS, ROOT, RUNS, acquire, file_hash, locked_panel,
    read, recordings, write_new,
)
from policy_spoken_provenance import SOURCE, compare, pcm_digest

FREEZE = BASE / "freeze.json"
INPUTS = RUNS / "inputs.jsonl"
BINDING = BASE / "capture.json"
CHOICE = BASE / "choice.json"


def frozen_sources():
    files = [PROTOCOL, PANEL, SOURCE, *sorted((ROOT / "scripts").glob("policy_spoken_*.py"))]
    files.extend(ROOT / "src" / path for path in (
        "inkling_duplex/engine.py", "inkling_duplex/llm.py", "inkling_duplex/phrases.py",
        "inkling_duplex/policy.py", "inkling_duplex/speech.py", "inkling_duplex/reasoning.py",
        "adaptive_s2s/asr.py", "adaptive_s2s/affect_onnx.py", "adaptive_s2s/word_focus.py",
        "adaptive_s2s/causal_prosody.py", "adaptive_s2s/event_stream.py",
        "adaptive_s2s/focus_cue.py", "adaptive_s2s/affect_runtime.py",
    ))
    return {str(p.relative_to(ROOT)): file_hash(p) for p in files}


def preflight(freeze=False, scoring=False):
    manifest = frozen_sources()
    if freeze:
        write_new(FREEZE, manifest)
    expected = read(FREEZE)
    if scoring:
        keys = [k for k in expected if not k.startswith("src/")]
        manifest = {k: manifest.get(k) for k in keys}
        expected = {k: expected[k] for k in keys}
    if expected != manifest:
        raise ValueError("Frozen spoken inputs or implementation changed")
    return read(PROTOCOL)


def verify_assets(runtime):
    for name, sha in runtime["assets"].items():
        if file_hash(ROOT / name) != sha:
            raise ValueError(f"Unexpected acoustic asset {name}")
    if platform.python_version() != runtime["python"]:
        raise ValueError("Changed Python runtime")
    for name, expected in runtime["versions"].items():
        if importlib.metadata.version(name) != expected:
            raise ValueError(f"Changed package {name}")


def build(runtime):
    if os.getenv("HF_HUB_OFFLINE") != "1" or Path.cwd() != ROOT:
        raise ValueError("Run offline from the project root")
    import torch
    from faster_whisper.utils import _MODELS

    from adaptive_s2s.asr import cached_model_path
    from adaptive_s2s.causal_prosody import CausalProsodyAnalyzer
    from inkling_duplex.engine import Settings
    from inkling_duplex.speech import WhisperWordRecognizer

    torch.set_num_threads(1)
    asr = runtime["asr"]
    path = Path(cached_model_path(_MODELS[asr["model_name"]]))
    if path.name != asr["revision"] or file_hash(path / "model.bin") != asr["model_sha256"]:
        raise ValueError("Expected the frozen base.en revision")
    recognizer = WhisperWordRecognizer(asr["model_name"], align_ctc=asr["align_ctc"])
    settings = Settings(**runtime["settings"])
    if asdict(settings) != runtime["settings"] | {"join_unspoken": False}:
        raise ValueError("Expected unchanged pause_wall fields and no history join")
    analyzer = CausalProsodyAnalyzer.from_checkpoint(affect_path=settings.affect_encoder)
    return settings, recognizer, analyzer


def capture_one(settings, recognizer, analyzer, key, payload):
    import numpy as np
    import soundfile as sf

    from inkling_duplex.engine import preview_prosody
    from inkling_duplex.speech import INPUT_RATE, recognize_speech, to_rate
    from policy_spoken_arms import ARMS, prepare

    audio, rate = sf.read(io.BytesIO(payload), dtype="float32")
    samples = to_rate(audio, rate, INPUT_RATE)
    if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all():
        raise ValueError(f"Invalid source audio for {key}")
    analyzer.reset()
    result = recognize_speech(recognizer, samples, numeric_spacing=settings.asr_numeric_spacing)
    heard = result.text
    cue = ""
    if heard:
        stream = settings.affect_stream(analyzer.affect)
        tick = stream.tick_samples
        for end in range(tick, len(samples) + 1, tick):
            stream.push(samples[end - tick:end])
        stream = stream.complete(samples)
        observation, _ = preview_prosody(analyzer, samples, heard, list(result.words), affect_stream=stream)
        cue = settings.delivery(observation, stream, len(samples))
    return {
        "key": key, "source_rate": rate, "samples": len(samples),
        "audio_sha256": hashlib.sha256(payload).hexdigest(),
        "pcm16_sha256": pcm_digest(payload),
        "pcm_sha256": hashlib.sha256(samples.tobytes()).hexdigest(),
        "heard": heard, "cue": cue,
        "requests": {arm: prepare(settings, heard, cue, arm) for arm in ARMS},
    }


def load_inputs(panel):
    rows = [json.loads(line) for line in INPUTS.read_text().splitlines()]
    inputs = {r["key"]: r for r in rows}
    expected = {f"{r['row']}/{t}" for r in panel for t in REGIONS}
    if len(rows) != len(inputs) or inputs.keys() != expected:
        raise ValueError("Missing or duplicated waveform")
    return inputs


def identity(inputs):
    source = read(SOURCE)["pcm16"]
    audit = compare(source, {k: t["pcm16_sha256"] for k, t in inputs.items()})
    if audit["duplicates"] or audit["misassigned"]:
        raise ValueError("Invalid reader pairing")
    return {
        "freeze": file_hash(FREEZE), "inputs": file_hash(INPUTS), "n": len(inputs),
        "distinct_pcm": len({x["pcm_sha256"] for x in inputs.values()}),
        "source_wavs": audit,
        "samples": sum(x["samples"] for x in inputs.values()),
    }


def verify_inputs():
    panel = read(PANEL)["questions"]
    inputs = load_inputs(panel)
    if read(BINDING) != identity(inputs):
        raise ValueError("Changed acoustic capture")
    return inputs


def capture(runtime, panel, resume=False):
    if BINDING.exists() or INPUTS.exists() != resume:
        raise FileExistsError("Capture already sealed or incorrect resume mode")
    started = time.perf_counter()
    RUNS.mkdir(exist_ok=True)
    stamp = RUNS / "capture-start.json"
    if not stamp.exists() and not resume:
        write_new(stamp, {"freeze": file_hash(FREEZE)})
    if read(stamp)["freeze"] != file_hash(FREEZE):
        raise ValueError("Changed capture setup")
    prior = [json.loads(line) for line in INPUTS.read_text().splitlines()] if resume else []
    settings, recognizer, analyzer = build(runtime)
    n = len(panel) * len(REGIONS)
    with INPUTS.open("a" if resume else "x") as out:
        for i, (key, payload) in enumerate(recordings(panel), 1):
            if i <= len(prior):
                old = prior[i - 1]
                if old["key"] != key or old["audio_sha256"] != hashlib.sha256(payload).hexdigest():
                    raise ValueError("A prior capture is out of sequence")
                continue
            record = capture_one(settings, recognizer, analyzer, key, payload)
            out.write(json.dumps(record, allow_nan=False) + "\n")
            out.flush()
            if i % 6 == 0:
                wall = time.perf_counter() - started
                eta = wall * (n - i) / (i - len(prior))
                print(i, n, "elapsed", round(wall, 1), "remaining", round(eta, 1), flush=True)
    info = identity(load_inputs(panel))
    write_new(BINDING, info)
    print(info)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "check", "capture"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    spec = preflight(args.stage == "freeze")
    acquire(DATA, spec["files"])
    panel, _ = locked_panel(spec)
    verify_assets(spec["runtime"])
    print("records", len(panel) * len(REGIONS), "freeze", file_hash(FREEZE), flush=True)
    if args.stage == "capture":
        capture(spec["runtime"], panel, args.resume)


if __name__ == "__main__":
    main()
