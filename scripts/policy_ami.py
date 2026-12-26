from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import groupby
from pathlib import Path

import numpy as np

from inkling_duplex.policy import final_cue
from inkling_duplex.policy_planner import tokens, voice_features

DATA = Path("data/conversation/ami_scenario")
DEST = Path("out/policy/planner")
CHECKPOINT = Path("out/causal_prosody_v5_rank/student.pt")


_ALIASES = {
    "yeah": "yes",
    "yep": "yes",
    "yup": "yes",
    "ok": "okay",
    "kay": "okay",
    "hm": "mm",
    "hmm": "mm",
    "mmhm": "mm",
    "i": "subject",
    "we": "subject",
    "you": "subject",
    "he": "subject",
    "she": "subject",
    "they": "subject",
    "am": "be",
    "is": "be",
    "are": "be",
    "was": "be",
    "were": "be",
    "my": "owner",
    "your": "owner",
    "his": "owner",
    "her": "owner",
    "our": "owner",
    "their": "owner",
}
_SLOTS = frozenset(
    [
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "today",
        "tomorrow",
        "yesterday",
        "morning",
        "afternoon",
        "evening",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
    ]
)
_FILLERS = frozenset(["uh", "um", "erm", "huh", "er", "well", "actually", "oh", "ah", "like"])


def templates(text):
    text = text.lower().replace("’", "'").replace("won't", "will not").replace("can't", "can not")
    for suffix, form in (("n't", " not"), ("'ll", " will"), ("'m", " am"), ("'re", " are"), ("'ve", " have")):
        text = text.replace(suffix, form)
    sequence = (
        "slot" if w in _SLOTS or w.isdigit() else _ALIASES.get(w, w)
        for w in tokens(text)
        if w not in _FILLERS
    )
    words = [word for word, _ in groupby(sequence)]
    return {("first", *words[:3]), ("last", *words[-3:])} | {
        ("middle", *words[i : i + 4]) for i in range(len(words) - 3)
    }


def block_templates(train, candidates):
    replies = set().union(*(templates(row["text"]) for row in train))
    prompts = set().union(*(templates(row["source"]) for row in train if row["source"]))
    return [
        row
        for row in candidates
        if row["source"]
        and replies.isdisjoint(templates(row["text"]))
        and prompts.isdisjoint(templates(row["source"]))
    ]


def read_rows(directory: Path, split: str):
    path = directory / f"ami_{split}.jsonl"
    metadata = json.loads((directory / "ami_inputs.json").read_text())
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != metadata[split]["sha256"]:
        raise ValueError(f"Modified {split} observations")
    rows = [json.loads(line) for line in data.splitlines()]
    if not rows or len({r["key"] for r in rows}) != len(rows):
        raise ValueError(f"Empty or duplicated {split} observations")
    for row in rows:
        if (
            row["split"] != split
            or row["annotation"] not in ("UNC", "PART", "POS")
            or row["target"] != int(row["annotation"] != "POS")
        ):
            raise ValueError(f"Invalid {split} observation")
        if json.JSONDecoder().raw_decode(row["cue"])[0] != row["text"]:
            raise ValueError("Audio transcript mismatch")
    return rows


def disjoint(train, test):
    for key in ("team", "meeting", "speaker", "key"):
        if {r[key] for r in train} & {r[key] for r in test}:
            raise ValueError(f"Training data overlaps evaluation {key}")


def evaluation_rows(directory):
    train, test = read_rows(directory, "train"), read_rows(directory, "test")
    disjoint(train, test)
    return test, block_templates(train, test)


def swap_groups(rows, *, exact_count=False):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if not voice_features(row["text"], row["cue"]):
            continue
        size = len(tokens(row["text"]))
        bucket = size if exact_count else int(np.searchsorted((1, 3, 8), size))
        groups[row["speaker"], bucket].append(i)
    return [np.array(ids) for ids in groups.values() if len(ids) > 1]


def donors(groups, rng):
    for indices in groups:
        cycle = rng.permutation(indices)
        yield from zip(cycle, np.roll(cycle, 1), strict=True)


def rebind(text, donor):
    tags = final_cue(donor["text"], donor["cue"])
    if not tags:
        raise ValueError("Cannot swap an unreliable cue")
    prefix = json.dumps(text, ensure_ascii=False)
    n = len(text.split())
    bounds = "w1" if n == 1 else f"w{max(1, n - 3)}-w{n}"
    return f"{prefix} {bounds} " + " ".join(f"{k}={v}" for k, v in tags.items())


def owner_sets(entries):
    speakers, teams, meetings = {}, {}, set()
    for entry in entries:
        split = entry["split"]
        if split not in ("train", "validation", "test") or entry["meeting"] in meetings:
            raise ValueError("Unknown split or duplicate AMI meeting")
        meetings.add(entry["meeting"])
        if teams.setdefault(entry["team"], split) != split:
            raise ValueError("AMI team appears in two splits")
        for person in entry["speakers"].values():
            if speakers.setdefault(person, split) != split:
                raise ValueError("AMI speaker appears in two splits")
    return speakers


def eligible(row):
    return (
        row["clean"]
        and row.get("global_speaker")
        and row.get("norm_text")
        and row["ap_types"] in (["UNC"], ["PART"], ["POS"])
    )


def observation(frames, words, model, q):
    from adaptive_s2s.causal_prosody import (
        BANDS,
        FRAME_S,
        STEPS,
        SpanCue,
        _analyze_span,
        extract_ranking_summary,
    )

    if not words:
        raise ValueError("Missing word alignment")
    first = max(0, math.floor(words[0][1] / FRAME_S + 1e-6))
    stop = min(len(frames), math.floor(words[-1][2] / FRAME_S + 1e-6))
    segment = np.array(frames[first:stop], dtype=np.float32, copy=True)
    n = len(words)
    if len(segment) < STEPS:
        return SpanCue(1, n, "unknown", "unknown", "unknown", "missing")
    offset = first * FRAME_S
    relative = [(w, a - offset, b - offset) for w, a, b in words]
    start = max(0, n - 4)
    for i in range(start + 1, n):
        if relative[i][1] - relative[i - 1][2] >= 0.35:
            start = i
    channels = segment[:, BANDS:]
    db = channels[:, 0] * 12
    aux = {
        "db": db,
        "rel_db": db,
        "f0": np.where(channels[:, 4] > 0, 160 * 2 ** (channels[:, 1] * 0.75), 0),
        "rel_pitch_st": channels[:, 2] * 5,
        "pitch_slope": channels[:, 3] * 3,
        "strength": (channels[:, 5] + 1) * 0.5,
        "spectral_tilt": channels[:, 6],
        "evidence": (channels[:, 9] + 1) * 0.5,
    }
    pred = model.predict_events(segment)
    hidden = pred["hidden"]
    span = _analyze_span(
        relative, (start, n), aux, pred["event_probs"], 4.2, q, model, hidden, pred["overlap_probs"]
    )
    if span.evidence == "good":
        summary, mean = extract_ranking_summary(segment, aux, model, pred, q)
        rank = model.predict_ranking_turn(hidden, summary, np.zeros_like(mean), np.zeros_like(summary), 0)
        span.ranking_active = True
        span.hesitation_score = rank["hesitation_score"]
        span.urgency_score = rank["urgency_score"]
        span.hesitation_likely = span.hesitation_score >= q.ranking_hesitation_high_thr
        span.urgency_likely = span.urgency_score >= q.ranking_urgency_high_thr
    return span


def extract(entry, root, model, quantiles):
    from adaptive_s2s.causal_prosody import format_cue_suffix

    name = entry["meeting"]
    frames = np.load(root / "causal" / f"{name}.npy", mmap_mode="r")
    for line in (root / "turns" / f"{name}.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not eligible(row):
            continue
        if (
            any(row[k] != entry[k] for k in ("split", "meeting", "team"))
            or entry["speakers"][row["speaker"]] != row["global_speaker"]
        ):
            raise ValueError(f"Wrong provenance for {row['da_id']}")
        words = row["words"]
        text = " ".join(" ".join(w[0] for w in words).split())
        span = observation(frames, words, model, quantiles)
        yield {
            "key": row["da_id"],
            "split": entry["split"],
            "team": entry["team"],
            "speaker": row["global_speaker"],
            "meeting": name,
            "source": row["source_text"] or "",
            "annotation": row["ap_types"][0],
            "target": int(row["ap_types"][0] != "POS"),
            "text": text,
            "cue": format_cue_suffix(text, [span]),
            "span": asdict(span),
        }


def main():
    import torch

    from adaptive_s2s.causal_prosody import load_causal_student

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, q, fingerprint = load_causal_student(args.checkpoint)
    expected = json.loads(Path("experiments/ranking/v5_ranking_metrics.json").read_text())[
        "checkpoint_sha256"
    ]
    if fingerprint != expected:
        raise ValueError("Use the frozen v5 rank checkpoint")
    entries = json.loads((args.data / "manifest.json").read_text())
    ownership = owner_sets(entries)
    upstream = json.loads((args.data.parent / "manifest.json").read_text())
    ranking = json.loads(Path("experiments/ranking/astra_ami_sbc_rankings.json").read_text())["pairs"]
    upstream_train = {s for m in upstream if m["split"] == "train" for s in m["speakers"].values()}
    upstream_train.update(p["speaker"] for p in ranking if p["split"] == "train" and p["corpus"] == "ami")
    if {s for s, split in ownership.items() if split != "train"} & upstream_train:
        raise ValueError("Upstream training speakers overlap the AMI evaluation")
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"checkpoint": fingerprint}
    seen = set()
    for split in ("train", "validation", "test"):
        selected = [m for m in entries if m["split"] == split]
        counts = Counter()
        path = args.out / f"ami_{split}.jsonl"
        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as f:
            for idx, entry in enumerate(selected):
                for line in extract(entry, args.data, model, q):
                    if line["key"] in seen:
                        raise ValueError("Repeated annotation")
                    seen.add(line["key"])
                    f.write(json.dumps(line, allow_nan=False) + "\n")
                    counts[line["span"]["evidence"]] += 1
                if idx % 20 == 0:
                    print(split, idx + 1, len(selected), sum(counts.values()), flush=True)
        tmp.replace(path)
        report[split] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "evidence": dict(counts)}
        print(split, counts, flush=True)
    (args.out / "ami_inputs.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
