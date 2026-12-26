from __future__ import annotations

import csv
import json
import os
from collections import Counter

import numpy as np
import soxr
from benchmark_synthesis_delivery import OUTPUT_RATE, STUDY, digest, rows
from check_synthesis_contour import RATE, waveform
from evaluate_synthesis_delivery import new_edits, stage_records
from synthesis_study import PRIOR


def disagreements(observations):
    clips = {(r["key"], r["arm"]): r for r in observations}
    for row in observations:
        if row["arm"] == row["reference"]:
            continue
        ref = clips[row["key"], row["reference"]]["whisper_transcript"]
        alt = row["whisper_transcript"]
        if new_edits(row["text"], ref, alt) or new_edits(row["text"], alt, ref):
            yield row


def secondary_decoder(config):
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        config["model"], revision=config["revision"], local_files_only=True,
        allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"],
    )
    model = WhisperModel(
        path, device="cpu", compute_type=config["precision"], cpu_threads=1, num_workers=1, local_files_only=True,
    )

    def decode(audio, beam):
        segments, _ = model.transcribe(
            audio, language="en", beam_size=beam, temperature=0.0, vad_filter=False, condition_on_previous_text=False,
        )
        return " ".join(s.text.strip() for s in segments)

    return decode


def check():
    config = json.loads((STUDY / "development/whisper.json").read_text())
    if config["beam_size"] != 1 or config != json.loads((STUDY / "holdout/whisper.json").read_text()):
        raise ValueError("Expected matched greedy Whisper settings")
    settings = dict(baseline=config, secondary=dict(beam5=dict(beam=5, pad_ms=0), shifted=dict(beam=1, pad_ms=10)))
    folder = STUDY / "word_checks"
    folder.mkdir(parents=True, exist_ok=True)
    metadata = folder / "config.json"
    if metadata.is_file() and json.loads(metadata.read_text()) != settings:
        raise ValueError("Cannot mix different decoder checks")
    metadata.write_text(json.dumps(settings, indent=2) + "\n")
    log = folder / "decodes.jsonl"
    cache = {r["pcm_sha256"]: r for r in rows(log)}
    decode = None
    results = []
    for stage in ("development", "holdout"):
        directory = STUDY / stage
        table = directory / "observations.csv"
        if digest(table) != json.loads((directory / "summary.json").read_text())["table_sha256"]:
            raise ValueError("Primary evaluation table changed")
        with table.open() as stream:
            observations = list(csv.DictReader(stream))
        recordings, transcripts = stage_records(stage)
        for row in disagreements(observations):
            pair = dict(stage=stage, key=row["key"], text=row["text"], arm=row["arm"], reference=row["reference"])
            for label in ("reference", "arm"):
                clip = recordings[row["key"], row[label]]
                base = PRIOR if stage == "development" and row[label].startswith("old_") else directory
                audio = waveform(base, clip)
                fingerprint = clip["pcm_sha256"]
                if fingerprint not in cache:
                    if decode is None:
                        decode = secondary_decoder(config)
                    pcm = soxr.resample(audio, OUTPUT_RATE, RATE)
                    record = dict(pcm_sha256=fingerprint)
                    for name, mode in settings["secondary"].items():
                        pad = mode["pad_ms"] * RATE // 1000
                        record[name] = decode(np.pad(pcm, (pad, 0)), mode["beam"])
                    cache[fingerprint] = record
                    with log.open("a") as stream:
                        print(json.dumps(record), file=stream)
                    print(len(cache), clip["file"], flush=True)
                pair[label + "_heard"] = cache[fingerprint] | {m: t[fingerprint] for m, t in transcripts.items()}
            before, after = pair["reference_heard"], pair["arm_heard"]
            for direction, a, b in (("new", before, after), ("recovered", after, before)):
                pair[direction] = {
                    m: new_edits(row["text"], a[m], b[m]) for m in ("whisper", "beam5", "shifted", "ctc", "ctc_shifted")
                }
            results.append(pair)
    counts = Counter()
    for pair in results:
        category = pair["stage"] + "_" + pair["arm"].split("_")[0]
        counts[category + "_disagreements"] += 1
        for direction in ("new", "recovered"):
            edits = pair[direction]
            if edits["whisper"]:
                counts[category + "_" + direction] += 1
                if edits["beam5"] and edits["shifted"]:
                    counts[category + "_" + direction + "_both_checks"] += 1
    report = dict(settings=settings, selection="paired_whisper_disagreements_only", human_ratings=0,
                  counts=counts, pairs=results)
    (folder / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Paired disagreements", len(results), "distinct re-decodes", len(cache))


if __name__ == "__main__":
    os.nice(12)
    os.environ["HF_HUB_OFFLINE"] = "1"
    check()
