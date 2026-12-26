from __future__ import annotations

import argparse
import json
import re
from bisect import bisect_left
from itertools import accumulate, groupby
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from benchmark_policy_check import (
    cluster_effect,
    eligible,
    evaluate,
    load_experiment,
    pair_report,
    shuffle_report,
)
from benchmark_policy_planner import ranking
from policy_check_data import DATA, DEST, digest, recording
from train_policy_check import ARTIFACT

from inkling_duplex.policy_planner import tokens

WINDOW = 1.5
RESULTS = Path("experiments/policy/check_listener.json")


def transcript(raw):
    from prepare_sbc import markers

    speaker = None
    for line in raw.splitlines():
        if not line.strip():
            continue
        start, end, *parts = line.strip().split(maxsplit=2)
        rest = parts[0] if parts else ""
        if named := re.match(r"^([^\s:]+):\s*(.*)$", rest):
            name, rest = named[1].upper(), named[2]
            speaker = None if "X" in name or "?" in name else name
        text, _ = markers(rest)
        if text and float(end) > float(start):
            yield float(start), float(end), speaker, " ".join(tokens(text))


def next_speaker(events, duration):
    sequence = sorted(events, key=lambda item: item[0])
    starts = [start for start, *_ in sequence]
    latest = list(accumulate((item[1] for item in sequence), max))
    outcomes = {}
    for start, end, person, text in sequence:
        key = start, end, text
        if key in outcomes or person is None or end + WINDOW > duration:
            outcomes[key] = None
            continue
        i = bisect_left(starts, end)
        if latest[i - 1] > end:
            outcomes[key] = None
            continue
        if i == len(sequence) or starts[i] - end > WINDOW:
            outcomes[key] = 0
            continue
        speakers = set()
        limit = min(end + WINDOW, starts[i] + 0.04)
        while i < len(sequence) and starts[i] <= limit:
            speakers.add(sequence[i][2])
            i += 1
        outcomes[key] = int(person not in speakers) if None not in speakers and len(speakers) == 1 else None
    return outcomes


def projected_rows(archive, rows, data, out):
    for meeting, members in groupby(rows, key=lambda row: row["meeting"]):
        block = list(members)
        frames, records = recording(data, out, block[0]["split"], meeting)
        events = transcript(archive.read(f"TRN/{meeting}.trn").decode("latin1"))
        labels = next_speaker(events, len(frames) / 50)
        for row in block:
            record = records[int(row["key"].split("/")[1])]
            key = record["start"], record["end"], row["text"]
            if key not in labels:
                raise ValueError(f"Transcript and meeting differ at {row['key']}")
            if labels[key] is not None:
                yield row | {"marked": row["target"], "target": labels[key]}


def describe(ev):
    action = ev.fused >= ev.threshold
    pairs = pair_report(ev, require_voice=True)
    return {
        "n": len(ev.y),
        "speaker_changes": int(ev.y.sum()),
        "mean": float(ev.y.mean()),
        "hints": int(action.sum()),
        "change_rate_when_hinted": float(ev.y[action].mean()) if action.any() else None,
        "change_rate_when_unhinted": float(ev.y[~action].mean()) if (~action).any() else None,
        "text": ranking(ev.y, ev.words),
        "fused": ranking(ev.y, ev.fused),
        "paired": cluster_effect(ev),
        "same_speaker_same_words": {
            key: value
            for key, value in pairs.items()
            if key in ("pairs", "groups") or key.endswith("_rank_accuracy")
        },
    }


def run(args):
    result = {"policy_sha256": digest(args.model), "window_s": WINDOW}
    with ZipFile(args.sbc / "SBCorpus.zip") as archive:
        for split in ("validation", "other", "test"):
            model, budget, rows, _, meta = load_experiment(args.data, args.model, split)
            active = [row for row in rows if eligible(row)]
            observed = list(projected_rows(archive, active, args.sbc, args.data))
            ev = evaluate(observed, model, budget)
            unmarked = np.array([not row["marked"] for row in observed])
            result[split] = {
                "input_sha256": meta["sha256"],
                "excluded": len(active) - len(observed),
                "all": describe(ev),
                "unmarked": describe(ev.subset(unmarked)),
                "shuffle": shuffle_report(ev),
            }
            print(split, len(observed), result[split]["all"]["paired"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sbc", type=Path, default=DATA)
    parser.add_argument("--data", type=Path, default=DEST)
    parser.add_argument("--model", type=Path, default=ARTIFACT)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    report = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
