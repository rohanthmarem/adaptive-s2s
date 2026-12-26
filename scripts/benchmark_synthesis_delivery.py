from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf
from benchmark_synthesis_contour import (
    OUTPUT_RATE, Inference, KokoroOnnxVoice, blocks, digest, hash_array, plans, rows, synthesize_with_style,
)
from check_synthesis_contour import transcribe, waveform
from synthesis_study import (
    ARMS, PRIOR, ROOT, SEED, STRENGTHS, STUDY as DEFAULT_STUDY, holdout, select_profile, source_profile,
)

from inkling_duplex.synthesis_contour import PITCH_INPUT

BUNDLE = ROOT / "out/synthesis/contour"
STUDY = Path(os.environ.get("SYNTHESIS_DELIVERY_DIR", DEFAULT_STUDY)).expanduser().resolve()
ASR = ("ctc", "ctc_shifted", "whisper")


class StudyFiles:
    def __init__(self, directory, config):
        self.directory = directory
        self.folder = directory / "contour"
        self.folder.mkdir(exist_ok=True, parents=True)
        metadata = self.folder / "config.json"
        if metadata.exists() and json.loads(metadata.read_text()) != config:
            raise ValueError("Use a different directory after changing the study configuration")
        metadata.write_text(json.dumps(config, indent=2) + "\n")
        self.log = self.folder / "renders.jsonl"
        records = rows(self.log)
        self.records = {r["file"]: r for r in records}
        if len(records) != len(self.records):
            raise ValueError("Duplicate synthesis records")

    @staticmethod
    def filename(record):
        return f"{record['key']}-{record['arm']}.wav"

    def has(self, description):
        name = self.filename(description)
        row = self.records.get(name)
        if row is None:
            return False
        if any(row[k] != value for k, value in description.items()) or not (self.folder / name).is_file():
            raise ValueError(f"Missing or stale recording {name}")
        waveform(self.directory, row)
        return True

    def save(self, description, samples):
        name = self.filename(description)
        if name in self.records:
            raise ValueError(f"Duplicate recording {name}")
        if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all() or samples.dtype != np.float32:
            raise ValueError(f"Invalid PCM for {name}")
        row = description | dict(
            file=name, backend="contour", samples=len(samples), pcm_sha256=hash_array(samples),
        )
        sf.write(self.folder / name, samples, OUTPUT_RATE, subtype="FLOAT")
        with self.log.open("a") as stream:
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
        self.records[name] = row
        print(len(self.records), name, flush=True)


def development_plan():
    rng = random.Random(SEED)
    for split in ("main", "short", "transfer", "audit"):
        for case in blocks(split):
            arms = ["fixed", *(f"{profile}_{d}" for profile in STRENGTHS for d in ("h", "u"))]
            rng.shuffle(arms)
            for arm in arms:
                yield case | dict(arm=arm)


def holdout_plan():
    rng = random.Random(SEED)
    for case in holdout():
        arms = [*ARMS[1:], "old_h", "old_u"]
        rng.shuffle(arms)
        for arm in ("fixed", *arms):
            yield case | dict(arm=arm)


def locked_choice(root):
    directory = root / "development"
    report = directory / "summary.json"
    dev = json.loads(report.read_text())
    if dev["table_sha256"] != digest(directory / "observations.csv"):
        raise ValueError("Development observations changed after selection")
    if select_profile(dev["comparisons"]) != (dev["profile"], dev["qualifies"]):
        raise ValueError("The chosen profile does not match the locked rule")
    return dev["profile"], digest(report)


def prior_records():
    records = rows(PRIOR / "contour/renders.jsonl")
    return {(r["key"], r["arm"]): r for r in records}


def configuration(voice, stage, **options):
    config = json.loads((PRIOR / "contour/config.json").read_text())
    if (
        digest(BUNDLE / "kokoro.onnx") != config["manifest"]["graph_sha256"]
        or digest(BUNDLE / "synthesis.dylib") != config["manifest"]["library_sha256"]
        or digest(voice.tts.voices_path) != config["voices_sha256"]
    ):
        raise ValueError("This study requires the original CPU contour bundle and voices")
    return dict(
        stage=stage, bundle=config["manifest"], voices_sha256=config["voices_sha256"],
        protocol_sha256=digest(Path(__file__).with_name("synthesis_study.py")),
        runtime_sha256=digest(ROOT / "src/inkling_duplex/synthesis_contour.py"),
        cpu_threads=1, seed=SEED, **options,
    )


class Probe:
    def __init__(self, voice):
        self.voice = voice
        self.observer = Inference(voice)
        voice.warm()
        session = voice.tts._load().sess
        session.pitch = self.pitch = TrialPitch(session.pitch)

    def render(self, item, style):
        self.voice.voice = item["voice"]
        self.observer.calls.clear()
        pcm = synthesize_with_style(self.voice, item["text"], style)
        (feed, raw, peak), = self.observer.calls
        head = raw.tobytes().find(pcm.tobytes())
        if head < 0 or head % pcm.itemsize:
            raise ValueError("Expected one trimmed window")
        return pcm, item | dict(
            style=asdict(style) if style else None, phonemes=feed["tokens"].size - 2,
            input_sha256={k: hash_array(feed[k]) for k in ("tokens", "style", "speed")},
            engine_speed=feed["speed"].item(), control=feed[PITCH_INPUT].item(),
            raw_samples=len(raw), trimmed_head=head // pcm.itemsize, native_peak=peak,
        )


class TrialPitch:
    def __init__(self, caller):
        self.caller = caller
        self.factor = 1

    def get(self):
        return self.caller.get() * self.factor


def development():
    voice = KokoroOnnxVoice(cpu_bundle=BUNDLE, cpu_threads=1)
    files = StudyFiles(STUDY / "development", configuration(voice, "development", strengths=STRENGTHS))
    prior = prior_records()
    requests = plans()[0]["contour"]
    probe = None
    for item in development_plan():
        if files.has(item):
            continue
        if probe is None:
            probe = Probe(voice)
        arm = item["arm"]
        probe.pitch.factor = 1 if arm == "fixed" else STRENGTHS[arm.split("_")[0]]
        style = None if arm == "fixed" else requests["hold_" + arm[-1]]
        pcm, record = probe.render(item, style)
        original = prior[item["key"], "fixed"]
        if record["input_sha256"] != original["input_sha256"] or record["raw_samples"] != original["raw_samples"]:
            raise ValueError("Changed tokens, voice, speed or duration")
        if not record["control"] and hash_array(pcm) != original["pcm_sha256"]:
            raise ValueError("A neutral control differs from the original")
        files.save(record, pcm)


def held_out():
    profile, selection = locked_choice(STUDY)
    voice = KokoroOnnxVoice(cpu_bundle=BUNDLE, cpu_threads=1)
    config = configuration(voice, "holdout", profile=profile, selection_sha256=selection)
    files = StudyFiles(STUDY / "holdout", config)
    requests = plans()[0]["contour"]
    probe = None
    for item in holdout_plan():
        if files.has(item):
            continue
        if probe is None:
            probe = Probe(voice)
        arm = item["arm"]
        request = "hold_" + arm[-1] if arm.startswith("old_") else arm
        probe.pitch.factor = 1
        if arm.startswith(("both_", "hold_")):
            fixed = files.records[item["key"] + "-fixed.wav"]
            probe.pitch.factor = STRENGTHS[source_profile(profile, fixed["phonemes"])]
        pcm, record = probe.render(item, requests[request])
        files.save(record, pcm)


def recognize_all(directory, model):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    log = directory / f"{model}.jsonl"
    if not log.exists():
        requested = {r["pcm_sha256"] for r in rows(directory / "contour/renders.jsonl")}
        cache = [r for r in rows(PRIOR / log.name) if r["pcm_sha256"] in requested]
        if cache:
            metadata = directory / f"{model}.json"
            metadata.write_bytes((PRIOR / metadata.name).read_bytes())
            log.write_text("".join(json.dumps(r) + "\n" for r in cache))
    transcribe(directory, model)


def main():
    parser = argparse.ArgumentParser(description="Check word retention on matched CPU Kokoro output")
    parser.add_argument("stage", choices=("development", "holdout"))
    parser.add_argument("action", choices=("render", *ASR))
    args = parser.parse_args()
    os.nice(12)
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.action == "render":
        os.environ.update(INKLING_KOKORO_PITCH="1", INKLING_KOKORO_SAFE_LEVEL="0")
        if args.stage == "development":
            development()
        else:
            held_out()
    else:
        recognize_all(STUDY / args.stage, args.action)


if __name__ == "__main__":
    main()
