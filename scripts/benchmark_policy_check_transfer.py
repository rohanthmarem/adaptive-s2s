from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from benchmark_policy_check import (
    cluster_effect,
    eligible,
    evaluate,
    load_experiment,
    paired_ap,
    shuffle_report,
)
from benchmark_policy_check_interviews import DATA as CORAAL
from benchmark_policy_check_interviews import MANIFEST as CORAAL_MANIFEST
from benchmark_policy_check_interviews import records
from benchmark_policy_check_mrda import observations
from benchmark_policy_check_pairs import all_pairs
from benchmark_policy_planner import decisions, ranking
from calibrate_policy_check import CALIBRATION
from policy_ami import templates
from policy_check_data import DEST, components, digest, frame_range, read_split
from policy_icsi import DATA as ICSI
from policy_icsi import ID, interference
from train_policy_check import ARTIFACT

from inkling_duplex.policy_check import CheckPlanner, contour, question_form
from inkling_duplex.policy_planner import tokens

MANIFEST = "845a2a63ac16e8ea7431f2b91b6cb6dc2d17c53c7e712fc10edbae7f9323df04"
CALIBRATION_SHA = "0491f013ea2b63359d0b0c8b0b5560f487121872f947cf089e9abfc7dafc17b9"
RESULTS = Path("experiments/policy/check_transfer.json")


def sentences(nodes, fixes):
    words = []
    for el in nodes:
        if el.tag != "w":
            continue
        if el.get("punc") != "true":
            start = float(el.attrib["starttime"])
            end = fixes.get(el.get(ID), float(el.attrib["endtime"]))
            words.append((el.text or "", start, end))
            continue
        if el.text not in (".", "?"):
            continue
        current, words = words, []
        if not current:
            continue
        start, end = current[0][1], current[-1][2]
        if not 0.24 <= end - start <= 5.12:
            continue
        if any(right[1] - left[2] > 0.75 for left, right in pairwise(current)):
            continue
        text = " ".join(tokens(" ".join(w[0] for w in current)))
        if text:
            yield el.attrib[ID], start, end, text, int(el.text == "?")


def natural(root, planner):
    from prepare_conversation import ANNOTATIONS, DIGEST, WORD_END_FIXES, annotations

    if digest(root / "manifest.json") != MANIFEST or digest(root / ANNOTATIONS) != DIGEST:
        raise ValueError("Unexpected non-scenario meetings or transcripts")
    meetings = json.loads((root / "manifest.json").read_text())
    groups = components([m | {"speakers": set(m["speakers"].values())} for m in meetings])
    counts, result = Counter(), []
    with ZipFile(root / ANNOTATIONS) as archive:
        for meeting in meetings:
            name = meeting["meeting"]
            if not name.startswith(("EN", "IN")):
                raise ValueError("Do not reuse scenario meetings for the external punctuation check")
            if digest(root / "audio" / f"{name}.Mix-Headset.wav") != meeting["audio_sha256"]:
                raise ValueError("Unexpected AMI recording")
            frames = np.load(root / "causal" / f"{name}.npy", mmap_mode="r")[: meeting["samples"] // 320]
            if frames.shape != (meeting["samples"] // 320, 42):
                raise ValueError("Invalid non-scenario frame cache")
            events = annotations(archive, meeting)
            for channel, speaker in meeting["speakers"].items():
                overlap = interference(events, speaker)
                transcript = ElementTree.fromstring(archive.read(f"words/{name}.{channel}.words.xml"))
                for key, start, end, text, label in sentences(transcript, WORD_END_FIXES):
                    counts["timed_sentences"] += 1
                    i, j = frame_range(start, end)
                    if not 0 <= i < j <= len(frames):
                        raise ValueError("Out-of-range sentence")
                    if overlap(start, end):
                        counts["other_speech"] += 1
                        continue
                    if not eligible({"text": text}):
                        counts["protected"] += 1
                        continue
                    x = frames[i:j]
                    voice = contour(x)
                    active = (
                        planner.score(text) + planner.strength * planner.voice(voice) >= planner.threshold
                    )
                    if (planner.plan(text, x).action == "answer_check") != active:
                        raise ValueError("Live plan and cached score differ")
                    if planner.plan(text, x, evidence="noisy") != planner.plan(text, mode="text"):
                        raise ValueError("Weak speech changed a plan")
                    result.append(
                        {
                            "key": key,
                            "meeting": name,
                            "speaker": f"{name}/{speaker}",
                            "team": groups[name],
                            "target": label,
                            "text": text,
                            "voice": voice,
                        }
                    )
    if not result or len(result) != len({r["key"] for r in result}):
        raise ValueError("Missing or duplicate sentence IDs")
    return result, dict(counts)


def summary(rows, reference, balanced, budget, seen):
    old = evaluate(rows, reference, budget)
    ev = evaluate(rows, balanced, budget)
    if not np.array_equal(old.words, ev.words) or old.threshold != ev.threshold:
        raise ValueError("The lexical scores and decision threshold must stay fixed")
    novel = np.array([seen.isdisjoint(templates(r["text"])) and not question_form(r["text"]) for r in rows])
    implicit = ev.subset(novel)
    return {
        "n": len(rows),
        "positive": int(ev.y.sum()),
        "text": ranking(ev.y, ev.words) | decisions(ev.y, ev.words >= ev.threshold),
        "text_at_same_train_budget": decisions(ev.y, ev.words >= ev.budget),
        "original": ranking(ev.y, old.fused) | decisions(ev.y, old.fused >= ev.threshold),
        "balanced": ranking(ev.y, ev.fused) | decisions(ev.y, ev.fused >= ev.threshold),
        "changes_from_text": int(((ev.fused >= ev.threshold) != (ev.words >= ev.threshold)).sum()),
        "balanced_vs_text": cluster_effect(ev),
        "balanced_vs_original": paired_ap(rows, ev.y, old.fused, ev.fused),
        "within_recording_speaker_length_shuffle": shuffle_report(ev),
        "matched_duration_shuffle": shuffle_report(ev, match_duration=True),
        "novel_without_question_opener": {
            "n": len(implicit.y),
            "positive": int(implicit.y.sum()),
            "text": ranking(implicit.y, implicit.words),
            "original": ranking(implicit.y, old.fused[novel]),
            "balanced": ranking(implicit.y, implicit.fused),
            "balanced_vs_text": cluster_effect(implicit),
        },
    }


def report(args):
    if digest(CALIBRATION) != CALIBRATION_SHA:
        raise ValueError("Expected frozen train-only calibration")
    calibration = json.loads(CALIBRATION.read_text())
    train, meta = read_split(args.data, "train")
    if digest(ARTIFACT) != calibration["source_sha256"] or meta["sha256"] != calibration["train_sha256"]:
        raise ValueError("Original policy or training set changed")
    source = CheckPlanner.from_file(ARTIFACT)
    model = replace(source, strength=calibration["strength"])
    seen = set().union(*(templates(r["text"]) for r in train))
    budget = json.loads(ARTIFACT.read_text())["selection"]["budget_cutoffs"]["text"]

    def assess(rows):
        return summary(rows, source, model, budget, seen)

    rows, counts = natural(args.ami, model)
    primary = assess(rows)
    primary["same_speaker_same_words"] = all_pairs(evaluate(rows, model, budget))
    metrics = {
        "calibration_sha256": CALIBRATION_SHA,
        "ami_nonscenario_manifest_sha256": MANIFEST,
        "ami_nonscenario_counts": counts,
        "ami_nonscenario_weak_mismatches": 0,
        "ami_nonscenario_period_or_question": primary,
        "descriptive_replays": {},
    }
    print("non-scenario questions", primary["balanced_vs_text"], flush=True)
    prior = metrics["descriptive_replays"]
    for split in ("other", "test"):
        _, _, held, _, _ = load_experiment(args.data, ARTIFACT, split)
        prior["sbc_" + split] = assess([r for r in held if eligible(r)])
    acts = observations(args.icsi)
    prior["icsi_mrda"] = assess([r for r in acts if eligible(r) and not r["overlap"]])
    manifest = args.coraal / "manifest.json"
    if digest(manifest) != CORAAL_MANIFEST:
        raise ValueError("Unexpected interview sample")
    interviews, _ = records(args, json.loads(manifest.read_text()), model)
    prior["coraal"] = assess(interviews)
    for role in ("participant", "interviewer"):
        prior["coraal_" + role] = assess([r | {"team": r["person"]} for r in interviews if r["role"] == role])
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEST)
    parser.add_argument("--ami", type=Path, default=Path("data/conversation"))
    parser.add_argument("--coraal", type=Path, default=CORAAL)
    parser.add_argument("--icsi", type=Path, default=ICSI)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    result = report(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
