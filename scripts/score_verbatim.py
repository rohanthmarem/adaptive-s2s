import argparse
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from score_transcript import counts, reference, summarize

from adaptive_s2s.delivery_model import RATE

REPO = "nyralabs/CrisperWhisper2.0_small"
REVISION = "bcaecf0a584a1f600d8897fe6032b9e2e56429a7"
BLOCK = 300 * RATE


def transcribe(args, rows):
    from crisperwhisper import CrisperWhisperModel

    path = snapshot_download(REPO, revision=REVISION)
    device = args.device
    model = CrisperWhisperModel(
        path,
        backend="transformers",
        device=device,
        compute_type="float16" if device == "mps" else "float32",
    )
    results = args.out / "verbatim"
    results.mkdir(exist_ok=True, parents=True)
    for start in range(0, max(row["samples"] for row in rows), BLOCK):
        for row in rows:
            name = row["meeting"]
            target = results / f"{name}-{start}.json"
            if start >= row["samples"] or target.exists():
                continue
            data, sr = sf.read(
                args.data / "audio" / f"{name}.Mix-Headset.wav", start=start, frames=BLOCK, dtype="float32"
            )
            if sr != RATE or data.ndim != 1:
                raise ValueError("Unexpected AMI sample format")
            response = model.transcribe(data, sr=RATE, language="en", mode="verbatim", word_timestamps=True)
            spans = [
                (w.start + start / RATE, w.end + start / RATE)
                for w in response.words
                if re.fullmatch(r"\W*(?:uh|um)\W*", w.word, re.IGNORECASE)
            ]
            record = {"start": start, "n": len(data), "revision": REVISION, "spans": spans}
            target.write_text(json.dumps(record, allow_nan=False) + "\n")
            print(
                name, start / RATE, round(len(data) / RATE, 1), len(response.words), len(spans), flush=True
            )


def compare(args, rows):
    results = {"iou": {}, "midpoint": {}}
    for row in rows:
        name = row["meeting"]
        spans = []
        for start in range(0, row["samples"], BLOCK):
            obj = json.loads((args.out / "verbatim" / f"{name}-{start}.json").read_text())
            if (obj["revision"], obj["start"], obj["n"]) != (
                REVISION,
                start,
                min(BLOCK, row["samples"] - start),
            ):
                raise ValueError(f"Bad chunk metadata for {name}")
            spans.extend(obj["spans"])
        with np.load(args.data / f"{name}.npz") as data:
            truth = reference(data["labels"][:, 1])
        reading = json.loads((args.out / "full" / f"{name}.reading.json").read_text())
        events = [(e["start"], e["end"]) for e in reading["events"] if e["kind"] == "filler"]
        for comparison, by_meeting in results.items():
            by_meeting[name] = counts(truth, spans, events, comparison)
    report = {k: summarize(v) for k, v in results.items()}
    report.update(model=REPO, revision=REVISION)
    (args.out / "verbatim.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["iou"]["total"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/conversation"))
    parser.add_argument("--out", type=Path, default=Path("out/conversation"))
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--collect", action="store_true")
    opts = parser.parse_args()
    torch.set_num_threads(2)
    records = [r for r in json.loads((opts.data / "manifest.json").read_text()) if r["split"] == "test"]
    if opts.collect:
        transcribe(opts, records)
    else:
        compare(opts, records)
