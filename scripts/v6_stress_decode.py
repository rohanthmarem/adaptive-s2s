import argparse
import json
import time
from collections import Counter
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
from v6_note_alignment import PronouncedFocus, align, lexical
from v6_stress_asr import EXPRESSO, PROTOCOL, RATE, ROOT, audio, clips, digest, read

from adaptive_s2s.types import Transcript, Word

ENCODER = EXPRESSO.parent / "alpha157"
FOCUS = EXPRESSO / "focus.npz"
TIMES = ROOT / "timings"


def references(items):
    source = ROOT / "neutral.jsonl"
    if digest(source) != json.loads(PROTOCOL.read_text())["stress"]["neutral"]:
        raise ValueError("Untrusted neutral transcript")
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    if len(rows) != len(items) or any(set(r) != {"id", "text"} for r in rows):
        raise ValueError("Expected one unmarked transcript per clip")
    table = {row["id"]: row["text"] for row in rows}
    if set(table) != {item["id"] for item in items}:
        raise ValueError("Transcript identity mismatch")
    return table


def force(text, wave, refine):
    words = text.split()
    if not words or not all(lexical(w) for w in words):
        raise ValueError("Cannot align all text")
    grid = np.linspace(0, len(wave) / RATE, len(words) + 1)
    source = Transcript(text, [Word(w, float(a), float(b))
                               for w, a, b in zip(words, grid[:-1], grid[1:], strict=True)], source="locked")
    aligned = align(wave, source, refine=refine)
    if aligned is source:
        return Transcript(text, [], source="locked")
    return aligned


def asr_id(source, item):
    return digest(ROOT / "asr" / source / (item["sha256"] + ".json"))


def method():
    import v6_note_alignment

    from adaptive_s2s import delivery_words

    return [digest(Path(p)) for p in (PROTOCOL, __file__, v6_note_alignment.__file__, delivery_words.__file__)]


def prepare(source):
    from benchmark_policy_check_asr import WEIGHTS, recognizer

    from adaptive_s2s.delivery_words import refine_times

    if json.loads(PROTOCOL.read_text())["ctc"] != WEIGHTS:
        raise ValueError("Different alignment weights")
    items = clips(source)
    neutral = references(items) if source == "stress" else {}
    session, inverse = recognizer()
    refine = partial(refine_times, aligner=(session, {k: v for v, k in inverse.items()}))
    folder = TIMES / source
    folder.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    for i, record in enumerate(items):
        key = record["id"]
        path = folder / (record["sha256"] + ".json")
        stamp = [*method(), asr_id(source, record)]
        if path.is_file() and (row := json.loads(path.read_text()))["source"] == stamp:
            counts.update(row["status"])
            continue
        wave = audio(record)
        raw = read(ROOT / "asr" / source, record)
        start = time.perf_counter()
        aligned = align(wave, raw, refine=refine)
        duration = time.perf_counter() - start
        transcripts = {"raw": raw, "realigned": aligned}
        status = {"fallback": int(aligned is raw), "files": 1}
        if key in neutral:
            transcripts["aligned"] = force(neutral[key], wave, refine)
            status["unalignable"] = int(not transcripts["aligned"].words)
        if len(raw.words) != len(aligned.words) or any(a.text != b.text for a, b in zip(raw.words, aligned.words)):
            raise ValueError("Realignment changed the transcript")
        counts.update(status)
        row = {"source": stamp, "status": status, "seconds": duration,
               "times": {k: asdict(t) for k, t in transcripts.items()}}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, allow_nan=False))
        tmp.replace(path)
        if not i % 50:
            print("aligned", i + 1, flush=True)
    print(source, counts, flush=True)


def timed(source, record):
    path = TIMES / source / (record["sha256"] + ".json")
    row = json.loads(path.read_text())
    if row["source"] != [*method(), asr_id(source, record)]:
        raise ValueError("Word intervals are stale")
    for view, data in row["times"].items():
        transcript = Transcript(**{**data, "words": [Word(**w) for w in data["words"]]})
        yield view, transcript


def output_words(trace):
    return [{field: row[field] for field in ("text", "start", "end", "focus_id") if field in row}
            for row in trace["words"]]


def run():
    import torch
    from v6_packet_audit import replay
    from v6_tokens import encode_note

    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.note_codec import NoteCodec
    from adaptive_s2s.word_focus import WordFocus

    torch.set_num_threads(1)
    specs = json.loads(PROTOCOL.read_text())
    if (specs["encoder"] != digest(ENCODER / "ticks.onnx") or specs["readout"] != digest(ENCODER / "readout.pt")
            or specs["emphasis"] != digest(FOCUS)):
        raise ValueError("Unfrozen model")
    runtime = AffectRuntime.load(ENCODER)
    codec = NoteCodec.load(NoteCodec.from_units(runtime.units).serialize())
    head = WordFocus.load(FOCUS, ENCODER)
    views = {v: [] for v in specs["conditions"]}
    stats = {v: Counter() for v in views}
    items = clips("stress")
    for i, record in enumerate(items):
        wave = audio(record)
        for view, t in timed("stress", record):
            scorer = head if view == "raw" else PronouncedFocus(head)
            trace = encode_note(wave, runtime, runtime.units, t, specs["chunk"], specs["context"], focus=scorer)
            decoded, info = replay(codec, trace)
            if info["tone_error"] > 2e-6:
                raise ValueError("Tone packet mismatch")
            views[view].append({"id": record["id"], "words": output_words(decoded)})
            stats[view].update({k: info[k] for k in ("tokens", "words", "focus", "packet_bytes")})
        if not i % 50:
            print("encoded", i + 1, flush=True)
    report = {"protocol": digest(PROTOCOL), "methods": method(), "variants": {}}
    for name, data in views.items():
        if [r["id"] for r in data] != [r["id"] for r in items]:
            raise ValueError("Missing clips")
        path = ROOT / ("v6_" + name + ".jsonl")
        buffer = "".join(json.dumps(row, allow_nan=False) + "\n" for row in data)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(buffer)
        tmp.replace(path)
        report["variants"][name] = {**stats[name], "count": len(data), "sha256": digest(path)}
        print(name, stats[name])
    normalized = lambda s: tuple(v for w in s.replace("*", "").split() for v in lexical(w))
    probe = {normalized(c["text"]) for c in json.loads((EXPRESSO / "sources.json").read_text()) if c["split"] == "probe"}
    report["overlap"] = sum(normalized(s) in probe for s in references(items).values())
    (ROOT / "delivery.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", choices=["stress", "expresso"])
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare)
    else:
        run()
