from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from benchmark_policy_planner import (
    decisions,
    identical_words,
    predict,
    ranking,
    swapped,
)
from policy_ami import DEST, block_templates, disjoint, read_rows
from policy_icsi import ARCHIVE_SHA256, TAGS, digest
from train_policy import clustered_delta
from train_policy_planner import ARTIFACT

from inkling_duplex.policy_planner import ReplyPlanner, tokens, voice_features

MARKERS = re.compile(
    r"\b(?:maybe|perhaps|possibly|probably|but|depends|guess|might|suppose)\b", re.IGNORECASE
)


def length_match(rows, y, scores):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["speaker"], len(tokens(row["text"]))].append(i)
    hits = []
    speakers = []
    for (speaker, _), indices in groups.items():
        pos = [i for i in indices if y[i]]
        neg = [i for i in indices if not y[i]]
        if not pos or not neg:
            continue
        delta = scores[pos, None] - scores[neg]
        hits.append(float(np.mean((delta > 0) + 0.5 * (delta == 0))))
        speakers.append(speaker)
    return {
        "speaker_word_count_groups": len(hits),
        "speakers": len(set(speakers)),
        "within_group_rank_accuracy": clustered_delta(np.array(hits), speakers) if hits else None,
    }


def text_metrics(rows, model):
    p = predict([row | {"cue": ""} for row in rows], model)
    y = p.y
    hint = p.text >= model.threshold
    abstain = np.zeros(len(rows), dtype=bool)
    change = (hint == y).astype(int) - (abstain == y).astype(int)
    return {
        "n": len(rows),
        "speakers": len({r["speaker"] for r in rows}),
        "meetings": len({r["meeting"] for r in rows}),
        "labels": dict(Counter(r["annotation"] for r in rows)),
        "no_hint": decisions(y, abstain),
        "length_only": ranking(y, np.array([len(tokens(r["text"])) for r in rows])),
        "length_matched": length_match(rows, y, p.text),
        "text": decisions(y, hint) | ranking(y, p.text),
        "accuracy_minus_no_hint": {
            key: clustered_delta(change, [r[key] for r in rows], cluster=key)
            for key in ("speaker", "meeting")
        },
        "hints_by_label": dict(Counter(rows[i]["annotation"] for i in np.flatnonzero(hint))),
    }


def train_centers(train, model):
    features = [voice_features(r["text"], r["cue"]) for r in train]
    reliable = [x for x in features if x]
    total = Counter(key for f in reliable for key in f)
    return {
        k: float(
            sum(model.voice.weights[name] * n for name, n in total.items() if name.startswith(k + ":"))
            / len(reliable)
        )
        for k in ("terminal", "energy", "length", "rate")
    }


def component_scores(rows, model, centers):
    parts = []
    for row in rows:
        tags = voice_features(row["text"], row["cue"])
        centered = {k.split(":")[0]: model.voice.weights[k] - centers[k.split(":")[0]] for k in tags}
        parts.append(
            [
                centered.get("terminal", 0.0) + centered.get("energy", 0.0),
                centered.get("length", 0.0) + centered.get("rate", 0.0),
            ]
        )
    return np.array(parts).T


def acoustic_metrics(rows, model, centers, *, with_swaps=True):
    if not rows:
        return {"n": 0}
    p = predict(rows, model)
    y = p.y
    good = p.reliable
    pitch_energy, timing = component_scores(rows, model, centers)
    if not np.allclose(pitch_energy + timing, p.voice, atol=1e-6):
        raise ValueError("Component scores do not reproduce frozen model")
    stance = []
    hesitation = []
    for i in np.flatnonzero(good):
        span = rows[i]["span"]
        probs = span["stance_probs"]
        stance.append(probs["uncertain"] + probs["partial_agree"])
        hesitation.append(span["hesitation_score"])
    measures = {
        "n": len(rows),
        "positive": int(y.sum()),
        "speakers": len({r["speaker"] for r in rows}),
        "reliable": int(good.sum()),
        "reliable_positive": int(y[good].sum()),
        "evidence": dict(Counter(r["span"]["evidence"] for r in rows)),
        "no_hint": decisions(y, np.zeros(len(rows), dtype=bool)),
        "manual": decisions(y, p.manual),
        "text": ranking(y, p.text) | decisions(y, p.text >= model.threshold),
        "fused": ranking(y, p.fused) | decisions(y, p.fused >= model.threshold),
        "changed": int(np.sum((p.text >= model.threshold) != (p.fused >= model.threshold))),
        "reliable_only": {
            "voice": ranking(y[good], p.voice[good]),
            "text": ranking(y[good], p.text[good]),
            "fused": ranking(y[good], p.fused[good]),
            "text_plus_pitch_and_energy": ranking(y[good], (p.text + model.strength * pitch_energy)[good]),
            "text_plus_rate_and_length": ranking(y[good], (p.text + model.strength * timing)[good]),
            "v5_stance": ranking(y[good], np.array(stance)),
            "v5_hesitation": ranking(y[good], np.array(hesitation)),
        },
        "same_speaker_same_words": identical_words(rows, p),
    }
    if with_swaps:
        measures["same_speaker_length_bucket"] = swapped(rows, model, p)
        measures["same_speaker_exact_length"] = swapped(rows, model, p, exact_count=True)
    return measures


def read_icsi(data, inputs, name):
    path = data / f"icsi_{name}.jsonl"
    if digest(path) != inputs[name]["sha256"]:
        raise ValueError("Unexpected ICSI observations")
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    if len(rows) != inputs[name]["n"] or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Invalid ICSI observation count")
    for r in rows:
        if r["annotation"] not in TAGS or int(r["annotation"] != "s^aa") != r["target"]:
            raise ValueError("Invalid ICSI label")
    return rows


def transfer(data, planner):
    inputs = json.loads((data / "icsi_inputs.json").read_text())
    ami = json.loads((data / "ami_inputs.json").read_text())
    if inputs["archive"] != ARCHIVE_SHA256 or inputs["checkpoint"] != ami["checkpoint"]:
        raise ValueError("Mismatched acoustic model or ICSI archive")
    if json.loads(planner.read_text())["selection"]["train_sha256"] != ami["train"]["sha256"]:
        raise ValueError("Mismatched AMI training observations")
    model = ReplyPlanner.from_file(planner)
    train = read_rows(data, "train")
    centers = train_centers(train, model)
    text = read_icsi(data, inputs, "text")
    audio = read_icsi(data, inputs, "audio")
    if {r["speaker"] for r in train} & {r["speaker"] for r in text}:
        raise ValueError("Training speaker ID overlaps ICSI")
    by_key = {r["key"]: r for r in text}
    if any(any(by_key[r["key"]][k] != r[k] for k in ("text", "speaker", "target", "meeting")) for r in audio):
        raise ValueError("ICSI transcript/audio mismatch")
    novel = block_templates(train, text)
    clean = [r for r in audio if not r["overlap"]]
    test = read_rows(data, "test")
    disjoint(train, test)
    return {
        "inputs": inputs,
        "planner_sha256": digest(planner),
        "target": ["s^am", "s^aap", "s^arp"],
        "negative": ["s^aa"],
        "training_voice_centers": centers,
        "icsi": {
            "text_novel_exchange": text_metrics(novel, model),
            "text_novel_without_markers": text_metrics(
                [r for r in novel if not MARKERS.search(r["text"])], model
            ),
            "text_all": text_metrics(text, model),
            "audio_clean": acoustic_metrics(clean, model, centers),
            "audio_all": acoustic_metrics(audio, model, centers),
            "audio_overlap": acoustic_metrics(
                [r for r in audio if r["overlap"]], model, centers, with_swaps=False
            ),
            "audio_novel_exchange": acoustic_metrics(block_templates(train, clean), model, centers),
        },
        "ami": {
            "test_novel_exchange": acoustic_metrics(
                block_templates(train, test), model, centers, with_swaps=False
            ),
            "test_all": acoustic_metrics(test, model, centers, with_swaps=False),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEST)
    parser.add_argument("--planner", type=Path, default=ARTIFACT)
    parser.add_argument("--out", type=Path, default=Path("experiments/policy/transfer.json"))
    args = parser.parse_args()
    result = transfer(args.data, args.planner)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, allow_nan=False, sort_keys=True, indent=2) + "\n")
    for corpus in ("icsi", "ami"):
        for name, report in result[corpus].items():
            print(corpus, name, report["n"], report.get("text"), report.get("fused"))


if __name__ == "__main__":
    main()
