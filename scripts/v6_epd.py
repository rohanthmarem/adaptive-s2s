import argparse
import json
from collections import Counter
from pathlib import Path

from v6_alignment_transfer import ENCODER, FOCUS, selected, signature
from v6_stress_asr import PROTOCOL, RATE, ROOT, audio, digest, read, transcribe

from adaptive_s2s.focus_cue import peak
from adaptive_s2s.word_focus import WordFocus, encoder_digest

SOURCE = Path("experiments/reasoning/stress_epd_integrity.json")
WORK = ROOT / "epd"
PRED = WORK / "predictions"
ASR = WORK / "asr"


def validate(held, references, expected):
    table = {}
    ids = set()
    for r in references:
        if set(r) != {"id", "text"} or not r["text"].strip():
            raise ValueError("Reference must supply first clause only")
        table[r["id"]] = r["text"]
    for r in held:
        if set(r) != {"id", "path", "sha256"} or r["id"] != r["sha256"][:24]:
            raise ValueError("Expected opaque audio IDs")
        ids.add(r["id"])
    if ids != table.keys() or not len(ids) == len(held) == len(references) == expected:
        raise ValueError("Duplicate or missing clips")
    return [(r, table[r["id"]]) for r in held]


def inputs():
    record = json.loads(SOURCE.read_text())

    def rows(key):
        path = WORK / key
        if digest(path) != record["fingerprints"][key]:
            raise ValueError("Altered first clause set")
        return [json.loads(line) for line in path.read_text().splitlines()]

    return validate(rows("manifest.jsonl"), rows("neutral.jsonl"), record["records"])


def times(raw, aligner, states, duration):
    if not raw:
        return [], "missing"
    if aligner is None:
        return raw, "raw"
    bounds = aligner.align(states, [w["text"] for w in raw], duration)
    if bounds is None:
        return raw, "asr_fallback" if all({"start", "end"} <= w.keys() for w in raw) else "missing"
    words = [{"text": w["text"], "start": a, "end": b} for w, (a, b) in zip(raw, bounds, strict=True)]
    return words, "tick_ctc"


def package(identifier, words, timing, threshold):
    top = peak([w.get("focus_id", 0) for w in words])
    index, gap = top or (None, 0)
    return {"id": identifier, "words": [{"focus_id": 0, **w} for w in words], "timing": timing,
            "peak": index, "gap": gap, "gate": gap > threshold}


def recognize(items):
    from faster_whisper import WhisperModel
    from faster_whisper.utils import _MODELS

    from adaptive_s2s.asr import WhisperASR, cached_model_path

    engine = WhisperASR("base.en")
    folder = Path(cached_model_path(_MODELS[engine.model_name]))
    if digest(folder / "model.bin") != json.loads(PROTOCOL.read_text())["whisper"]:
        raise ValueError("Unrecognized ASR weights")
    ASR.mkdir(exist_ok=True)
    engine._model = WhisperModel(str(folder), device="cpu", compute_type="int8", cpu_threads=1, local_files_only=True)
    for i, (clip, _) in enumerate(items, 1):
        transcribe(clip, engine, ASR)
        if i % 50 == 0:
            print(i, flush=True)


def save(path, content):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(content)
    tmp.replace(path)


def decode(items, reference):
    import torch

    from adaptive_s2s.affect_runtime import AffectRuntime

    torch.set_num_threads(1)
    locked = json.loads(PROTOCOL.read_text())
    gate = json.loads(FOCUS.with_name("gate.json").read_text())
    stamp = encoder_digest(ENCODER)
    if (stamp != locked["encoder"] or stamp != gate["encoder"] or digest(FOCUS) != locked["emphasis"]
            or digest(ENCODER / "readout.pt") != locked["readout"] or gate["min_gap_exclusive"] != 206):
        raise ValueError("Unexpected deployed emphasis package")
    runtime = AffectRuntime.load(ENCODER)
    head = WordFocus.load(FOCUS, ENCODER)
    aligner = selected()
    outputs = {"reference": []} if reference else {"raw": [], "incremental": []}
    for i, (clip, text) in enumerate(items, 1):
        wave = audio(clip)
        stream = runtime.stream().complete(wave)
        states = torch.cat(stream.segments, dim=1)[0].float().numpy()
        if reference:
            raw = [{"text": w} for w in text.split()]
        else:
            raw = [{"text": w.text, "start": w.start, "end": w.end} for w in read(ASR, clip).words]
        for arm, dest in outputs.items():
            words, timing = times(raw, None if arm == "raw" else aligner, states, len(wave) / RATE)
            if timing != "missing":
                trace = {"audio_ms": len(wave) / 16, "words": words, "delay_ms": runtime.units.lag * 80}
                head.attach(trace, states)
            dest.append(package(clip["id"], words, timing, gate["min_gap_exclusive"]))
        if i % 100 == 0:
            print(i, flush=True)
    PRED.mkdir(exist_ok=True)
    summary = {"audio": digest(SOURCE), "code": digest(Path(__file__)), "encoder": stamp,
               "frozen": signature(), "outputs": {}}
    for arm, rows in outputs.items():
        path = PRED / (arm + ".jsonl")
        save(path, "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
        result = {"sha256": digest(path), "clips": len(rows), "timing": Counter(r["timing"] for r in rows),
                  "peak": sum(r["peak"] is not None for r in rows), "gate": sum(r["gate"] for r in rows)}
        summary["outputs"][arm] = result
        print(arm, result)
    save(PRED / ("reference.json" if reference else "recognized.json"), json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["reference", "transcribe", "recognized"])
    args = cli.parse_args()
    if args.stage == "transcribe":
        recognize(inputs())
    else:
        decode(inputs(), args.stage == "reference")
