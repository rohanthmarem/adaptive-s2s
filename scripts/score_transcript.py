import argparse
import json
import re
from pathlib import Path

import numpy as np
from train_conversation import intersecting_events

from adaptive_s2s.conversation_model import TICK, load_conversation
from adaptive_s2s.delivery import decode


def reference(labels):
    changes = np.diff(np.r_[False, labels == 1, False].astype(np.int8))
    return [
        (int(a) * TICK, int(b) * TICK)
        for a, b in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1), strict=True)
    ]


def matching(truth, hypotheses, metric):
    if metric == "iou":
        return intersecting_events(truth, sorted(hypotheses))
    if metric != "midpoint":
        raise ValueError("Unknown comparison metric")
    matches = set()
    remaining = set(range(len(hypotheses)))
    for index, (a, b) in enumerate(truth):
        candidates = []
        for j in remaining:
            left, right = hypotheses[j]
            distance = abs(a + b - left - right) / 2
            if distance <= 0.25 + 1e-8:
                candidates.append((-distance, j))
        if candidates:
            remaining.remove(max(candidates)[1])
            matches.add(index)
    return matches


def combine(text, acoustic):
    return sorted(
        acoustic
        + [
            (a, b)
            for a, b in text
            if all(max(a, c) >= min(b, d) and abs(a + b - c - d) > 0.5 for c, d in acoustic)
        ]
    )


def counts(truth, text, acoustic, metric):
    values = {"reference": len(truth)}
    matches = {}
    for name, spans in (("whisper", text), ("ids", acoustic), ("combined", combine(text, acoustic))):
        hits = matching(truth, spans, metric)
        values[name + "_hits"] = len(hits)
        values[name + "_predictions"] = len(spans)
        matches[name] = hits
    values["both"] = len(matches["whisper"] & matches["ids"])
    values["only_whisper"] = len(matches["whisper"] - matches["ids"])
    values["only_ids"] = len(matches["ids"] - matches["whisper"])
    return values


def summarize(rows):
    totals = {k: sum(row[k] for row in rows.values()) for k in next(iter(rows.values()))}
    for name in ("whisper", "ids", "combined"):
        tp = totals[name + "_hits"]
        predicted = totals[name + "_predictions"]
        totals[name + "_precision"] = tp / max(1, predicted)
        totals[name + "_recall"] = tp / max(1, totals["reference"])
        totals[name + "_f1"] = 2 * tp / max(1, predicted + totals["reference"])
    return {"total": totals, "by_meeting": rows}


def run(args):
    model = load_conversation(args.out / "wavlm-42/scratch.pt")
    results = {"iou": {}, "midpoint": {}}
    for entry in json.loads((args.data / "manifest.json").read_text()):
        if entry["split"] != "test":
            continue
        name = entry["meeting"]
        base = args.out / "full"
        packet = json.loads((base / f"{name}.tokens.json").read_text())
        reading = json.loads((base / f"{name}.reading.json").read_text())
        if packet["samples_16k"] != entry["samples"] or packet["transcript"]["model"] != "base.en":
            raise ValueError(f"Unexpected recording or ASR model for {name}")
        if reading["events"] != decode({**packet, "transcript": None}, model)["events"]:
            raise ValueError("Events must be reproducible without text")
        with np.load(args.data / f"{name}.npz") as data:
            truth = reference(data["labels"][:, 1])
        text = [
            (w["start"], w["end"])
            for w in reading["words"]
            if re.fullmatch(r"\W*(?:uh|um)\W*", w["text"], re.IGNORECASE)
        ]
        spans = [(r["start"], r["end"]) for r in reading["events"] if r["kind"] == "filler"]
        for key, meetings in results.items():
            meetings[name] = counts(truth, text, spans, key)
    report = {key: summarize(rows) for key, rows in results.items()}
    (args.out / "asr.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: r["total"] for k, r in report.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/conversation"))
    parser.add_argument("--out", type=Path, default=Path("out/conversation"))
    run(parser.parse_args())
