from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from benchmark_policy_check import Evaluation, cluster_effect, pair_report
from benchmark_policy_planner import decisions, ranking
from policy_ami import DATA, DEST, block_templates, disjoint, donors, read_rows
from policy_cases import planner_compounds, planner_controls
from policy_check_data import components, digest, frame_range
from policy_icsi import ARCHIVE_SHA256, causal_frames, meeting_rows, read_icsi
from policy_icsi import DATA as ICSI
from policy_metrics import check_reply
from sklearn.metrics import average_precision_score
from train_policy_planner import BLOCKED
from train_policy_qualification import ARTIFACT, ORIGINAL, ami_clips

from inkling_duplex.policy import ReplyTurn
from inkling_duplex.policy_planner import ReplyPlanner, planner_guard, tokens
from inkling_duplex.policy_qualification import (
    QualificationPlanner,
    qualification_voice,
)

RESULTS = Path("experiments/policy/qualification_results.json")


def icsi_clips(rows, root, inputs):
    import torch

    torch.set_num_threads(1)
    path = root / "ICSI_plus_NXT.zip"
    if digest(path) != ARCHIVE_SHA256:
        raise ValueError("ICSI annotation mismatch")
    with ZipFile(path) as archive:
        for meeting, members in groupby(rows, key=lambda r: r["meeting"]):
            wav = root / "audio" / f"{meeting}.interaction.wav"
            if digest(wav) != inputs["recordings"][meeting]:
                raise ValueError(f"Unexpected recording {meeting}")
            names = [
                n
                for n in archive.namelist()
                if n.startswith(f"ICSIplus/DialogueActs/{meeting}.") and n.endswith(".dialogue-acts.xml")
            ]
            index = {r["key"]: (r, words) for r, words in meeting_rows(archive, meeting, names)}
            frames = causal_frames(wav)
            for row in members:
                source, words = index[row["key"]]
                if not words or row["text"] != source["text"] or row["speaker"] != source["speaker"]:
                    raise ValueError("ICSI alignment and transcript disagree")
                start, end = frame_range(words[0][1], words[-1][2])
                if not 0 <= start <= end <= len(frames):
                    raise ValueError("Invalid ICSI boundaries")
                yield frames[start:end], frames[max(0, start - 100) : start]
            print(meeting, flush=True)


def score_rows(rows, clips, planner, previous, budget):
    records, text, correction, original, standalone = [], [], [], [], []
    strongest = (-np.inf, None, None)
    for row, (body, before) in zip(rows, clips, strict=True):
        t = row["text"]
        evidence = row["span"]["evidence"]
        protected = planner_guard(ReplyTurn.parse(t), ()) is not None
        feats = qualification_voice(t, body, before=before, evidence=evidence) if not protected else {}
        delta = planner.adjustment(feats)
        baseline = BLOCKED if protected else planner.score(t)
        first = planner.plan(t, mode="text")
        actual = planner.plan(t, body, before=before, evidence=evidence)
        if any(
            planner.plan(t, body, before=before, evidence=e) != first for e in ("missing", "noisy", "overlap")
        ):
            raise ValueError("Weak signal changed the text-only decision")
        if (actual.action == "tentative") != (baseline + delta >= planner.threshold):
            raise ValueError("Runtime and cached predictions disagree")
        if not feats and (actual != first or delta != 0):
            raise ValueError("A missing signal or protected request changed the plan")
        if delta > strongest[0] and feats:
            strongest = (delta, body.copy(), before.copy())
        records.append(row | {"voice": feats})
        text.append(baseline)
        correction.append(delta)
        original.append(BLOCKED if protected else previous.score(t, row["cue"]))
        standalone.append(
            baseline + planner.adjustment({k: v for k, v in feats.items() if not k.startswith("prior_")})
        )
    ev = Evaluation(
        records,
        np.array([r["target"] for r in rows]),
        np.array(text),
        np.array(correction),
        planner.threshold,
        budget,
    )
    return ev, np.array(original), np.array(standalone), strongest[1:]


def swap_score(planner, recipient, donor, *, exact_count=True):
    words = tokens(recipient["text"])
    old_count = len(tokens(donor["text"]))
    if recipient["speaker"] != donor["speaker"] or (exact_count and len(words) != old_count):
        raise ValueError("Voice swap outside the permitted group")
    features = donor["voice"].copy()
    features["letter_duration"] = features["duration"] - math.log(sum(map(len, words)))
    if len(words) != old_count:
        features["word_duration"] = features["duration"] - math.log(len(words))
        for key in ("voiced_runs", "pauses"):
            features[key] *= old_count / len(words)
    return planner.adjustment(features)


def shuffle(ev, planner, draws=256, *, exact_count=True):
    buckets = defaultdict(list)
    for i, r in enumerate(ev.rows):
        if r["voice"]:
            length = len(tokens(r["text"]))
            bucket = length if exact_count else int(np.searchsorted((1, 3, 8), length))
            buckets[r["speaker"], bucket].append(i)
    groups = [np.array(ids) for ids in buckets.values() if len(ids) > 1]
    if not groups:
        return {"n": 0}
    subset = np.concatenate(groups)
    y = ev.y[subset]
    if y.sum() == 0 or y.sum() == len(y):
        return {"n": len(y), "positive": int(y.sum())}
    rng = np.random.default_rng(42)
    cache = {}
    results = []
    for _ in range(draws):
        z = ev.words.copy()
        for i, j in donors(groups, rng):
            if (i, j) not in cache:
                cache[i, j] = swap_score(planner, ev.rows[i], ev.rows[j], exact_count=exact_count)
            z[i] += cache[i, j]
        pred = z[subset] >= ev.threshold
        results.append([average_precision_score(y, z[subset]), pred[y == 1].sum(), pred[y == 0].sum()])
    empirical = np.asarray(results)
    aligned = float(average_precision_score(y, ev.fused[subset]))
    return {
        "n": len(y),
        "positive": int(y.sum()),
        "draws": draws,
        "text_ap": float(average_precision_score(y, ev.words[subset])),
        "aligned": decisions(y, ev.fused[subset] >= ev.threshold) | {"ap": aligned},
        "shuffled_mean": dict(zip(("ap", "tp", "fp"), empirical.mean(axis=0).tolist(), strict=True)),
        "shuffled_ap_interval95": np.quantile(empirical[:, 0], [0.025, 0.975]).tolist(),
        "draws_match_or_exceed_aligned": int((empirical[:, 0] >= aligned).sum()),
    }


def controls(planner, frames):
    body, before = frames
    if body is None:
        raise ValueError("No usable recording for controls")
    cases = planner_controls() + planner_compounds()
    direct = 0
    for case in cases:
        history = [t for _, t in case.history]
        plan = planner.plan(case.text, body, before=before, evidence="good", history=history)
        if plan != planner.plan(case.text, mode="none", history=history) or plan.action == "tentative":
            raise ValueError("Policy overrode a protected request")
        if plan.direct_reply:
            if not check_reply(case, plan.direct_reply):
                raise ValueError("Automatic content check failed")
            direct += 1
    return {
        "n": len(cases),
        "changed": 0,
        "direct_verified": direct,
        "generation_pending": len(cases) - direct,
    }


def benchmark(rows, clips, train, planner, previous, cutoffs, *, use_novel):
    ev, original, standalone, frames = score_rows(rows, clips, planner, previous, cutoffs["text"])
    old_text = np.array(
        [
            previous.score(r["text"]) if score != BLOCKED else BLOCKED
            for r, score in zip(rows, original, strict=True)
        ]
    )
    masks = {"all": np.ones(len(rows), dtype=bool)}
    if use_novel:
        novel = {r["key"] for r in block_templates(train, rows)}
        masks["novel_exchange"] = np.array([r["key"] in novel for r in rows])
    report = {}
    for name, mask in masks.items():
        restricted = ev.subset(mask)
        y = restricted.y
        report[name] = restricted.metrics() | {
            "original": ranking(y, original[mask]) | decisions(y, original[mask] >= previous.threshold),
            "original_text": ranking(y, old_text[mask]) | decisions(y, old_text[mask] >= previous.threshold),
            "original_text_recalibrated": decisions(y, old_text[mask] >= cutoffs["recalibrated"]),
            "original_recalibrated": decisions(y, original[mask] >= cutoffs["recalibrated"]),
            "without_before": ranking(y, standalone[mask]) | decisions(y, standalone[mask] >= ev.threshold),
            "paired_effect": cluster_effect(restricted),
        }
    report.update(
        {
            "matched_shuffle": shuffle(ev, planner),
            "same_speaker_length_bucket": shuffle(ev, planner, exact_count=False),
            "same_speaker_same_words": pair_report(ev, require_voice=True),
            "protected": int((ev.words == BLOCKED).sum()),
            "weak_or_missing_mismatches": 0,
            "controls": controls(planner, frames),
        }
    )
    return report


def text_transfer(rows, planner, previous, cutoffs):
    y = np.array([row["target"] for row in rows])
    original = []
    candidate = []
    for row in rows:
        t = row["text"]
        blocked = planner_guard(ReplyTurn.parse(t), ()) is not None
        original.append(BLOCKED if blocked else previous.score(t))
        candidate.append(BLOCKED if blocked else planner.score(t))
    old, new = np.array(original), np.array(candidate)
    return {
        "n": len(rows),
        "positive": int(y.sum()),
        "original": ranking(y, old) | decisions(y, old >= previous.threshold),
        "original_recalibrated": decisions(y, old >= cutoffs["recalibrated"]),
        "text": ranking(y, new) | decisions(y, new >= planner.threshold),
        "text_at_same_train_budget": decisions(y, new >= cutoffs["text"]),
    }


def run(args):
    model = QualificationPlanner.from_file(args.model)
    previous = ReplyPlanner.from_file(args.original)
    selection = json.loads(args.model.read_text())["selection"]
    if digest(args.original) != selection["old_model_sha256"]:
        raise ValueError("Wrong original planner")
    train = read_rows(args.data, "train")
    if digest(args.data / "ami_train.jsonl") != selection["train_sha256"]:
        raise ValueError("Original AMI training data changed")
    cutoffs = selection["cutoffs"]
    result = {"model_sha256": digest(args.model)}
    for split in ("validation", "test"):
        rows = read_rows(args.data, split)
        disjoint(train, rows)
        name = "ami_validation" if split == "validation" else "ami_test_descriptive"
        metrics = benchmark(rows, ami_clips(rows, args.ami), train, model, previous, cutoffs, use_novel=True)
        result[name] = metrics | {"inputs_sha256": digest(args.data / f"ami_{split}.jsonl")}
        print(name, metrics["all"]["paired_effect"], flush=True)
    inputs = json.loads((args.data / "icsi_inputs.json").read_text())
    if (
        inputs["archive"] != ARCHIVE_SHA256
        or inputs["checkpoint"] != json.loads((args.data / "ami_inputs.json").read_text())["checkpoint"]
    ):
        raise ValueError("Mismatched audio or annotation archive")
    text = read_icsi(args.data, inputs, "text")
    audio = read_icsi(args.data, inputs, "audio")
    strict = block_templates(train, text)
    result["icsi_text_novel_descriptive"] = text_transfer(strict, model, previous, cutoffs)
    manifest = json.loads((args.icsi / "manifest.json").read_text())
    groups = components(manifest)
    clean = [r | {"team": groups[r["meeting"]]} for r in audio if not r["overlap"]]
    result["icsi_audio_descriptive"] = benchmark(
        clean, icsi_clips(clean, args.icsi, inputs), train, model, previous, cutoffs, use_novel=False
    )
    result["icsi_input_sha256"] = {k: inputs[k]["sha256"] for k in ("text", "audio")}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEST)
    parser.add_argument("--ami", type=Path, default=DATA)
    parser.add_argument("--icsi", type=Path, default=ICSI)
    parser.add_argument("--model", type=Path, default=ARTIFACT)
    parser.add_argument("--original", type=Path, default=ORIGINAL)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n")
    print(result["icsi_text_novel_descriptive"])


if __name__ == "__main__":
    main()
