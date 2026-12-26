from __future__ import annotations

import argparse
import gc
import os
from dataclasses import asdict
from types import SimpleNamespace

import soundfile as sf
import soxr

from synthesis_focus_graph import DEST, graph_digest
from synthesis_focus_native_study import (
    CHOICE, OPTIONS, REGISTERED, ROOT, STUDY, arms, batches, digest, frozen, plan, request, selected, write_json,
)
from synthesis_focus_render import (
    BASELINE, BUNDLE, ENCODER, PROJECTION, RATE, clip_id, locked, measure, onset, read, record_wave,
    renderer, v6, waveform,
)
from inkling_duplex.speech import KokoroOnnxVoice, WARM_PHRASES
from inkling_duplex.synthesis_focus_native import NativeVoice


def verify_inputs():
    from adaptive_s2s.tts import CACHE, calibration_path

    spec = read(REGISTERED)
    expected = {
        BASELINE / "kokoro.onnx": spec["base_graph"],
        BASELINE / "synthesis.dylib": spec["kernels"],
        DEST / "kokoro.onnx": spec["bundle"]["graph"],
        DEST / "synthesis.dylib": spec["kernels"],
        CACHE / "voices-v1.0.bin": spec["voices"],
        **{BUNDLE / key: value for key, value in spec["prior_stages"].items()},
    }
    if any(graph_digest(path) != value for path, value in expected.items()):
        raise ValueError("Kokoro graph, voice or kernel changed")
    if any(calibration_path(name).exists() for name in spec["design"]["speakers"]):
        raise ValueError("Unexpected voice speed calibration")


def load(engine):
    if engine != "native":
        return renderer("timed" if engine == "prior" else "original", 1)
    voice = KokoroOnnxVoice(cpu_bundle=DEST, cpu_threads=1)
    session = voice.tts._load().sess
    if session.get_providers() != ["CPUExecutionProvider"] or session.get_session_options().intra_op_num_threads != 1:
        raise ValueError("Expected single-threaded CPU inference")
    if [t.name for t in session.get_outputs()] != ["audio", "focus_steps"]:
        raise ValueError("Expected native timing output")
    model = NativeVoice(voice)
    model.synthesize(WARM_PHRASES[0])
    for text in WARM_PHRASES:
        model.synthesize(text)
    return voice, model


def path(folder, row, arm):
    return folder / "records" / (clip_id(row, arm) + ".json")


def synthesize(row, arm, voice, model, selected_shape):
    style = SimpleNamespace(speed=row["speed"])
    target = request(row, arm)
    voice.voice = row["voice"]
    kind = arm.split("_")[0]
    if kind == "neutral":
        audio, latency = measure(model.synthesize, row["text"], style)
        return audio, dict(status="neutral", words=[], latency=latency, calls=None, frames=0, attenuation_db=0)
    kwargs = {}
    if kind != "prior":
        kwargs.update(shape=OPTIONS.get(kind, selected_shape), mode="native" if kind in OPTIONS else kind)
    result, latency = measure(model.render, row["text"], style, target=target, **kwargs)
    prior = kind == "prior"
    return result.audio, dict(
        status=result.status, words=[asdict(w) for w in result.words], latency=latency,
        calls=2 * len(model.stages.events) if prior else result.calls,
        frames=None if prior else result.frames, attenuation_db=0 if prior else result.attenuation_db,
    )


def clip(folder, row, arm):
    record = read(path(folder, row, arm))
    if record["id"] != clip_id(row, arm) or record["pair"] != row["pair"] or record["arm"] != arm:
        raise ValueError("Wrong clip identity")
    return record


def all_records(folder, panel):
    for row in plan(panel):
        for arm in arms(panel):
            yield clip(folder, row, arm)


def render(folder, panel, shape):
    verify_inputs()
    (folder / "clips").mkdir(exist_ok=True)
    for block, engine, samples in batches(panel):
        todo = [(r, a) for r, a in samples if not path(folder, r, a).exists()]
        if not todo:
            continue
        (voice, model), startup = measure(load, engine)
        for row, arm in todo:
            sound, measurement = synthesize(row, arm, voice, model, shape)
            key = clip_id(row, arm)
            payload = dict(
                id=key, pair=row["pair"], block=block, engine=engine, arm=arm, startup=startup,
                onset_ms=onset(sound), **measurement, **record_wave(sound),
            )
            sf.write(folder / "clips" / (key + ".wav"), sound, RATE, subtype="FLOAT")
            write_json(path(folder, row, arm), payload)
        del model, voice
        gc.collect()
        print(block, engine, len(todo), flush=True)
    locked(folder / "signals.json", [
        {k: item[k] for k in ("id", "pcm_sha256", "samples")} for item in all_records(folder, panel)
    ])


def verify_detector():
    registered = read(REGISTERED)["detector"]
    expected = {
        ENCODER / "ticks.onnx": registered["encoder"], PROJECTION: registered["projection"],
        **{ROOT / file: signature for file, signature in registered["programs"].items()},
    }
    if any(digest(file) != signature for file, signature in expected.items()):
        raise ValueError("Frozen word detector changed")
    return registered


def evaluate(folder, stage):
    if stage == "detector":
        locked(folder / "detector.json", verify_detector())
    model = None
    for i, item in enumerate(all_records(folder, "held")):
        key = item["pcm_sha256"]
        dest = folder / stage / (key + ".json")
        if dest.exists():
            if read(dest)["pcm_sha256"] != key:
                raise ValueError("Corrupt evaluation record")
            continue
        wave = soxr.resample(waveform(folder, item), RATE, 16000)
        if stage == "asr":
            if model is None:
                from benchmark_spoken_reasoning import recognition

                model = recognition().transcribe
            transcript = model(wave)
            result = dict(text=transcript.text, words=[
                dict(text=w.text, start=float(w.start), end=float(w.end), prob=float(w.prob))
                for w in transcript.words
            ])
        else:
            clock = read(folder / "asr" / (key + ".json"))
            if clock["pcm_sha256"] != key:
                raise ValueError("Detector clock does not belong to this clip")
            if model is None:
                model = v6()
            result = model(wave, clock)
        write_json(dest, result | dict(pcm_sha256=key))
        if i % 20 == 0:
            print(stage, i + 1, flush=True)


def run(stage):
    signature = frozen()
    panel = "development" if stage in ("develop", "select") else "held"
    folder = STUDY / panel
    context = dict(protocol=signature, panel=panel, cpu_threads=1)
    shape = None
    if panel == "held":
        shape = selected(signature)
        context["selection"] = digest(CHOICE)
    folder.mkdir(parents=True, exist_ok=True)
    locked(folder / "settings.json", context)
    if stage in ("develop", "render"):
        render(folder, panel, shape)
        return
    if read(folder / "signals.json") != [
        {k: item[k] for k in ("id", "pcm_sha256", "samples")} for item in all_records(folder, panel)
    ]:
        raise ValueError("Signal manifest changed")
    if stage in ("asr", "detector"):
        evaluate(folder, stage)
        return
    from synthesis_focus_native_score import score, select

    if stage == "select":
        choice = select(folder, signature)
        locked(CHOICE, choice)
        print(choice["selected"], choice["eligible_requests"])
    elif stage == "score":
        if read(folder / "detector.json") != verify_detector():
            raise ValueError("Unregistered detector")
        result = score(folder, context)
        print(result["checks"])
        print(result["results"]["native"]["v6"]["strict_rate"])
    else:
        raise ValueError(f"Unknown stage {stage!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("develop", "select", "render", "asr", "detector", "score"))
    args = parser.parse_args()
    if os.environ.get("SYNTHESIS_FOCUS_PARENT") != str(os.getppid()):
        from synthesis_focus_guard import guarded

        guarded(f"native-{args.stage}", compact=True)
    else:
        run(args.stage)
