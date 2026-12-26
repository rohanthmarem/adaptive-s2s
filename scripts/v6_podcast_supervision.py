import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from v6_conversations import file_for, inventory
from v6_odyssey import LABELS, PodcastTeacher
from v6_odyssey_weights import FILES, STORE, checksum
from v6_spans import CORPORA, OUT, Spans, bounds

from adaptive_s2s.delivery_model import RATE, SAMPLES

MIN_TICKS = 13
MAX_OVERLAP = 0.10


def estimated_overlap(annotations):
    speakers = np.array([r["speaker"] for r in annotations])
    begin, end = [np.array([r[key] for r in annotations]) for key in ("start", "end")]
    for i, row in enumerate(annotations):
        if "overlap_ratio" in row:
            yield float(row["overlap_ratio"])
            continue
        lengths = np.minimum(end, end[i]) - np.maximum(begin, begin[i])
        yield float(lengths[speakers != speakers[i]].clip(min=0).sum() / max(end[i] - begin[i], 1e-6))


def eligible(data):
    if data.split != "train":
        raise ValueError("No development or test pseudo-labels allowed")
    lookup = {k: i for i, k in enumerate(data.keys)}
    for record in inventory()[0]:
        source = record["source"]
        if source not in CORPORA:
            continue
        folder = Path(record["folder"]) / ("turns" if source == "ami_scenario" else "")
        meeting = record["meeting"]
        path = file_for(record)
        info = sf.info(path)
        if info.samplerate != RATE:
            raise ValueError(f"Expected 16 kHz speech in {path}")
        with (folder / f"{meeting}.jsonl").open() as f:
            turns = [json.loads(line) for line in f]
        entries = []
        for j, overlap in enumerate(estimated_overlap(turns)):
            i = lookup.get(f"{meeting}/{j}")
            if i is None or data.length[i] < MIN_TICKS or not 0 <= overlap <= MAX_OVERLAP:
                continue
            _, a, b = bounds(turns[j], info.frames // SAMPLES)
            if data.length[i] != b - a:
                raise ValueError(f"Changed span timing for {data.keys[i]}")
            entries.append((i, a, b))
        if entries:
            yield meeting, path, np.asarray(sorted(entries, key=lambda row: row[2] - row[1]))


def read_windows(handle, entries):
    windows = []
    for _, a, b in entries:
        handle.seek(int(a * SAMPLES))
        wave = handle.read(int((b - a) * SAMPLES), dtype="float32", always_2d=True).mean(1)
        if len(wave) != (b - a) * SAMPLES or not np.isfinite(wave).all():
            raise ValueError("Invalid conversation sample")
        windows.append(wave)
    return windows


def compute(model, path, entries, batch):
    outputs, checks = [], []
    with sf.SoundFile(path) as handle:
        for start in range(0, len(entries), batch):
            waves = read_windows(handle, entries[start:start + batch])
            values, _ = model.predict(waves)
            if not np.isfinite(values).all():
                raise ValueError(f"Invalid predictions from {path.stem}")
            outputs.append(values)
            if not start:
                solo, _ = model.predict(waves[:1])
                checks.append(float(np.max(abs(solo - values[:1]))))
    if not np.isfinite(checks).all() or max(checks) > 0.005:
        raise ValueError(f"Excessive padding drift for {path.stem}: {checks}")
    return np.concatenate(outputs), max(checks)


def run(args):
    data = Spans(args.folder, "train")
    rows = list(eligible(data))
    ids = np.concatenate([entry[:, 0] for _, _, entry in rows])
    mask = np.zeros(len(data.keys), dtype=bool)
    mask[ids] = True
    if int(mask.sum()) != len(ids):
        raise ValueError("Duplicate turns in supervision set")
    print(len(rows), "sources", len(ids), "spans", round(data.length[ids].sum() * SAMPLES / RATE / 3600, 3),
          "hours of spans", flush=True)
    if args.inventory:
        return
    summaries = {}
    source_hashes = {meeting: checksum(path) for meeting, path, _ in rows}
    for task in args.tasks:
        teacher = None
        folder = args.out / "spans" / task
        folder.mkdir(parents=True, exist_ok=True)
        values = np.zeros((len(mask), len(LABELS[task])), np.float32)
        errors = []
        start = time.perf_counter()
        for number, (meeting, path, entries) in enumerate(rows, 1):
            cache = folder / f"{meeting}.npz"
            if not cache.is_file():
                if args.pack:
                    raise ValueError(f"Missing pseudo-labels for {meeting}")
                if teacher is None:
                    teacher = PodcastTeacher(task, args.device)
                scores, error = compute(teacher, path, entries, args.batch)
                temp = cache.with_suffix(".temp.npz")
                np.savez(temp, entries=entries, source=source_hashes[meeting], teacher=teacher.sha, error=error, y=scores)
                temp.replace(cache)
            with np.load(cache) as record:
                if not (record["teacher"] == FILES[task][1] and record["source"] == source_hashes[meeting]
                        and np.array_equal(entries, record["entries"]) and np.isfinite(record["y"]).all()):
                    raise ValueError(f"Stale task cache at {cache}")
                errors.append(float(record["error"]))
                values[entries[:, 0]] = record["y"]
            print(task, number, len(rows), meeting, len(entries), round(time.perf_counter() - start, 2), flush=True)
            if number == args.limit:
                return
        del teacher
        summaries[task] = {"sha": FILES[task][1], "labels": LABELS[task], "max_padding_error": max(errors),
                           "mean": values[mask].mean(0).tolist(), "sd": values[mask].std(0).tolist(),
                           "targets_sha": hashlib.sha256(values).hexdigest()}
        summaries[task]["targets"] = values
    if args.pack:
        if set(summaries) != set(LABELS):
            raise ValueError("Packaging requires both teachers")
        with np.load(args.folder / "auxiliary.npz") as original:
            if str(original["sha"]) != data.id or str(original["split"]) != "train":
                raise ValueError("Mismatched training data")
            archive = args.out / "attributes.part.npz"
            targets = np.concatenate([summaries[k].pop("targets") for k in ("Categorical", "Multi-Attributes")], 1)
            np.savez(archive, **original, podcast=targets, podcast_mask=mask, podcast_meta=json.dumps(summaries))
            archive.replace(args.out / "attributes.npz")
        report = {"models": summaries, "train_sha": data.id, "eligible": len(ids), "sources": len(rows),
                  "minimum_ticks": MIN_TICKS, "maximum_overlap": MAX_OVERLAP,
                  "sum_span_seconds": float(data.length[mask].sum() * SAMPLES / RATE)}
        (args.out / "targets.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", choices=list(LABELS), default=list(LABELS))
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--folder", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, default=STORE)
    torch.set_num_threads(1)
    run(parser.parse_args())
