import argparse
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from scripts import v6_prosem as ps
from scripts import v6_recorded_ko as ko
from scripts import v6_recorded_panel as panel
from scripts import v6_translate_corpus as cut

ARMS = ko.DECODING["controls"]
STEPS = ("source", "decisions", "audio", "readback")
CORE = (
    "scripts/v6_recorded_eval.py",
    "scripts/v6_recorded_ko.py",
    "scripts/v6_recorded_panel.py",
    "scripts/v6_turn_codes.py",
    "src/adaptive_s2s/turn_codes.py",
    "src/adaptive_s2s/affect_runtime.py",
    "src/adaptive_s2s/affect_onnx.py",
    "src/adaptive_s2s/causal_prosody.py",
    "src/adaptive_s2s/utterance_tokens.py",
    "scripts/v6_prosem_audio.py",
)
SPEECH = ("src/inkling_duplex/speech.py", "src/adaptive_s2s/tts.py")
LANGUAGE = (
    "scripts/v6_turn_reply.py",
    "src/inkling_duplex/turn_language.py",
    "src/inkling_duplex/utterance_bridge.py",
    "src/inkling_duplex/qwen_audio_runtime.py",
    "src/inkling_duplex/qwen_audio_bridge.py",
    "src/inkling_duplex/acoustic_generation.py",
)


def inputs(part, stage, previous=None):
    binding = {"mode": part, "step": stage, "panel": ps.committed(panel.record("panel"))}
    if previous is not None:
        binding["previous"] = panel.key(previous)
    code = CORE
    if stage in ("audio", "readback"):
        code += SPEECH
    if stage == "source":
        binding["vocabulary"] = ps.committed(ps.receipt("qwen_inputs"))
    if stage == "decisions":
        code += LANGUAGE
        binding["bridge"] = ps.committed(cut.receipt("bytes_predictions"))
        binding["tokenizer"] = ps.committed(ps.receipt("qwen_inputs"))
    binding["code"] = {path: ps.committed(Path(path)) for path in code}
    return binding


def log_dir(part, stage):
    if part not in ("dev", "test") or stage not in STEPS:
        raise ValueError("Invalid recording step")
    return panel.ROOT / part / stage


def load_one(path, fingerprint, step, codec=None):
    record = json.loads(path.read_bytes())
    if record["binding"] != fingerprint or record["key"] != path.stem:
        raise ValueError("Mixed or reordered recording")
    data = record["data"]
    if step == "source":
        if ko.clean(data["transcript"]) != data["transcript"] or data["audio_s"] <= 0:
            raise ValueError("Malformed Korean transcript")
        codec.unpack(bytes.fromhex(data["packet"]))
    elif step == "decisions":
        if sorted(data) != sorted(ARMS):
            raise ValueError("Missing translation controls")
        for value in data.values():
            n = value["generated_count"]
            if (
                type(n) is not int
                or not 0 <= n <= ko.DECODING["max_new_tokens"]
                or not isinstance(value["text"], str)
                or type(value["limited"]) is not bool
                or (value["limited"] and n != ko.DECODING["max_new_tokens"])
                or (n == 0 and (value["text"] or value.get("reason") not in ("asr", "length")))
            ):
                raise ValueError("Malformed generation")
    elif step == "audio":
        wav = path.with_suffix(".wav")
        if data["sha"] != ps.digest(wav) or not data["samples"]:
            raise ValueError("Spoken output changed")
    elif not isinstance(data["text"], str):
        raise ValueError("Malformed English readback")
    return data


def keys(cohort):
    return {r["key"]: (speaker, r) for speaker, rows in cohort.items() for r in rows}


def unique_texts(decisions):
    phrases = {}
    for item in decisions.values():
        for arm in ARMS:
            text = ko.spoken_text(item[arm])
            if text:
                phrases[ps.sha(text)] = text
    return phrases


def contexts(stage, cohort, previous):
    if stage in ("source", "decisions"):
        return keys(cohort)
    if stage == "audio":
        return unique_texts(previous)
    return dict.fromkeys(previous)


def checked(part, stage, cohort, past):
    previous = past[-1][0] if past else None
    tasks = contexts(stage, cohort, past[-1][1] if past else None)
    folder = log_dir(part, stage)
    if set(tasks) != {p.stem for p in folder.glob("*.json")}:
        raise ValueError("Task inventory changed or incomplete")
    if stage == "audio" and set(tasks) != {p.stem for p in folder.glob("*.wav")}:
        raise ValueError("Audio inventory changed")
    codecs = load_codecs() if stage == "source" else {}
    binding = inputs(part, stage, previous)
    signature = panel.key(binding)
    data = {}
    hashes = {}
    for name, task in tasks.items():
        path = folder / (name + ".json")
        codec = codecs[ps.other(task[0])] if stage == "source" else None
        data[name] = load_one(path, signature, stage, codec)
        hashes[name] = ps.digest(path)
    return {"inputs": binding, "count": len(data), "sha256": panel.key(hashes)}, data


def history(part, cohort, stages):
    past = []
    for step in stages:
        entry, data = checked(part, step, cohort, past)
        receipt = (
            panel.read(step)
            if part == "test"
            else json.loads((panel.ROOT / part / (step + ".json")).read_bytes())
        )
        if receipt != {"design": ps.committed(panel.DESIGN), **entry}:
            raise ValueError("Recorded translation history changed")
        past.append((entry, data))
    return past


def load_codecs():
    manifest = ps.read("qwen_inputs")
    return {source: ko.wire.reader(source, manifest) for source in ps.SPEAKERS}


def decide(translate, task, processed):
    target, row = task
    own, other = processed[row["key"]], processed[row["donor"]]
    if row["key"] == row["donor"]:
        raise ValueError("Swap control would use real audio")
    result = {}
    for arm in ARMS:
        packet = bytes.fromhex((other if arm == "swapped" else own)["packet"])
        start = time.perf_counter()
        output = translate(
            ps.other(target), own["transcript"], packet, "audio" if arm == "swapped" else arm
        )
        result[arm] = {**output, "ms": 1000 * (time.perf_counter() - start)}
    return result


def sound(speaker, text, path):
    wave = ko.synthesize(speaker, text)
    dest = path.with_suffix(".wav")
    tmp = path.with_suffix(f".{os.getpid()}.part")
    ko.render(tmp, wave)
    tmp.replace(dest)
    return {"sha": ps.digest(dest), "samples": len(wave)}


def listen(recognizer, path):
    from inkling_duplex.speech import INPUT_RATE, to_rate

    wave, rate = sf.read(path, dtype="float32")
    if (
        wave.ndim != 1
        or not len(wave)
        or not np.isfinite(wave).all()
        or rate != ko.OUTPUT["rate"]
        or np.abs(wave).max() < 1e-5
    ):
        raise ValueError("Invalid synthesized recording")
    return {"text": recognizer.transcribe(to_rate(wave, rate, INPUT_RATE))}


@contextmanager
def process(part, stage, previous):
    if stage == "source":
        from scripts.local_gpu import acquire_gpu

        with acquire_gpu("Korean recorded benchmark"):
            path = ko.validate_asr()
            if ps.verify_zip() != ps.read("audio")["archive"]:
                raise ValueError("Source waveform archive changed")
            runtime, _ = ko.wire.load_encoder()
            streams = {
                ps.other(k): ko.wire.TurnStream(runtime, v) for k, v in load_codecs().items()
            }
            try:
                with ZipFile(ps.ARCHIVE) as z:

                    def read(_, task):
                        speaker, row = task
                        return ko.read_turn(
                            z.read(row["file"]),
                            streams[speaker],
                            lambda wave: ko.recognize(wave, path),
                        )

                    yield read
            finally:
                ko.release_asr()
    elif stage == "decisions":
        translate = ko.Translator(ps.SPEAKERS)
        yield lambda _, task: decide(translate, task, previous)
    elif stage == "audio":
        speaker = ko.voice()
        yield lambda path, text: sound(speaker, text, path)
    elif stage == "readback":
        from inkling_duplex.speech import WhisperWordRecognizer

        recognizer = WhisperWordRecognizer(model_name="base.en", align_ctc=False)
        yield lambda path, _: listen(recognizer, log_dir(part, "audio") / (path.stem + ".wav"))
    else:
        raise ValueError("Unknown step")


def run(part, stage, seconds):
    start = time.monotonic()
    cohort = panel.roster(part)
    past = history(part, cohort, STEPS[: STEPS.index(stage)])
    previous = past[-1][1] if past else None
    folder = log_dir(part, stage)
    binding = inputs(part, stage, past[-1][0] if past else None)
    fingerprint = panel.key(binding)
    todo = contexts(stage, cohort, previous)
    paths = {folder / (k + ".json"): v for k, v in todo.items()}
    pending = {p: v for p, v in paths.items() if not p.exists()}
    if pending:
        folder.mkdir(exist_ok=True, parents=True)
        codecs = load_codecs() if stage == "source" else {}
        for path, task in paths.items():
            if path not in pending:
                codec = codecs[ps.other(task[0])] if stage == "source" else None
                load_one(path, fingerprint, stage, codec)
        with process(part, stage, previous) as apply:
            for i, (path, task) in enumerate(pending.items(), len(todo) - len(pending) + 1):
                if time.monotonic() - start >= seconds:
                    print("paused", stage, i - 1, len(todo), flush=True)
                    return
                data = apply(path, task)
                ps.write_json(path, {"key": path.stem, "binding": fingerprint, "data": data})
                if i % 10 == 0 or i == 1 or i == len(todo):
                    print(stage, i, len(todo), round(time.monotonic() - start, 2), flush=True)
    receipt, _ = checked(part, stage, cohort, past)
    if receipt["inputs"] != binding:
        raise ValueError("Inference source changed during run")
    if part == "test":
        panel.lock(stage, receipt)
    else:
        ps.write_json(
            folder.with_suffix(".json"), {"design": ps.committed(panel.DESIGN), **receipt}
        )
    print("complete", part, stage, receipt["count"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["dev", "test"])
    parser.add_argument("stage", choices=STEPS)
    parser.add_argument("--seconds", type=float, default=86400)
    args = parser.parse_args()
    run(args.part, args.stage, args.seconds)
