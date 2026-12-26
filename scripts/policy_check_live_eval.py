from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np
from benchmark_policy_check import eligible, paired_ap
from benchmark_policy_check_asr import pcm
from benchmark_policy_check_hidden import count_actions
from benchmark_policy_planner import decisions, ranking
from eval_policy import write_lines
from policy_check_data import DATA, digest
from policy_check_hidden import FrozenCache, cpu
from policy_check_live_data import (
    BASE,
    BUNDLE,
    CROSS,
    HEAD,
    OUT,
    PROTOCOL,
    RESULTS,
    assign_donors,
    identifier,
    inventory,
    paired,
    signals,
)
from policy_check_projection import write
from rapidfuzz.distance import Levenshtein
from threadpoolctl import threadpool_limits
from train_policy_planner import BLOCKED

from adaptive_s2s.causal_prosody import extract_causal_frames
from inkling_duplex.policy_check import contour
from inkling_duplex.policy_check_hidden import HiddenCheckPlanner
from inkling_duplex.policy_planner import tokens

ARMS = ("text", "contour", "hidden", "full_endpoint", "reference_slice", "missing")


def question_scores(planner, text, quality, alternatives):
    active = eligible({"text": text}) and bool(tokens(text))
    words = planner.base.score(text) if active else (-BLOCKED if "?" in text else BLOCKED)
    scores = {"text": words}
    for key, (frames, hidden) in alternatives.items():
        delta = planner.acoustic_delta(hidden, frames) if active and quality == "good" else 0.0
        scores[key] = words + delta
    return active, scores


def evaluate_turn(planner, record, frames, hidden, exact_frames, exact_hidden):
    text, check = record["text"], record["check"]
    quality = check["evidence"]
    stop = check["speech_samples"] // 320
    x, steps = frames[:stop], hidden[: stop // 4]
    lexical = planner.base.plan(text, mode="text")
    crops = {"hidden": (x, steps), "reference_slice": (exact_frames, exact_hidden)}
    active, scores = question_scores(planner, text, quality, crops | {"full_endpoint": (frames, hidden)})
    variant = planner.plan(text, steps, frames=x, evidence=quality)
    missing = planner.plan(text, evidence="good")
    weak = planner.plan(text, steps, frames=x, evidence="weak")
    if variant.action != check["action"] or missing != lexical or weak != lexical:
        raise ValueError("Live, reference or missing-cue plan mismatch")
    if not active and variant != lexical:
        raise ValueError("Acoustic intervention bypassed an instruction or marked question")
    if quality != "good" and variant != lexical:
        raise ValueError("Invalid evidence changed the lexical decision")
    scores["missing"] = scores["text"]
    scores["contour"] = planner.base.score(text, x, evidence=quality) if active else scores["text"]
    reference = record.get("reference_text", "")
    if tokens(reference) and tokens(text):
        _, alternate = question_scores(planner, reference, quality, crops)
        scores.update({"exact_asr_" + k: z for k, z in alternate.items()})
    for k, plan in (
        ("text", lexical),
        ("hidden", variant),
        ("contour", planner.base.plan(text, x, evidence=quality)),
    ):
        if (plan.action == "answer_check") != bool(active and scores[k] >= planner.base.threshold):
            raise ValueError(f"Score and deployed action disagree for {k}")
    return {
        "active": active,
        "usable": bool(active and quality == "good" and contour(x)),
        "scores": scores,
    }


def evaluate(out, rows):
    protocol = digest(PROTOCOL)
    planner = HiddenCheckPlanner.from_file(HEAD, encoder=BUNDLE, baseline=BASE)
    cache = FrozenCache(BUNDLE)
    accepted, all_rows = [], []
    for meeting, group in groupby(rows, key=lambda r: r["meeting"]):
        refs = list(group)
        audio = DATA / "audio" / f"{meeting}.wav"
        units = list(pcm(audio, [(r["start"], r["end"]) for r in refs]))
        blocks = [extract_causal_frames(x)[0] for x in units]
        steps = cache.steps(blocks)
        for r, x, frames, hidden in zip(refs, units, blocks, steps, strict=True):
            record = json.loads((out / "turns" / f"{identifier(r)}.json").read_text())
            if (
                record["key"] != r["key"]
                or record["protocol_sha256"] != protocol
                or record["utterance_sha256"] != hashlib.sha256(x).hexdigest()
                or paired(r["key"]) != ("reference_text" in record)
            ):
                raise ValueError("Mismatched replay identity")
            row = {k: r[k] for k in ("key", "speaker", "team", "target", "meeting", "start", "end")}
            row.update(record, reference_words=r["text"], protected_reference=not eligible(r))
            all_rows.append(row)
            if record["endpoints"] == record["recognized"] == 1:
                full, ticks = signals(out, record, full=True)
                row.update(evaluate_turn(planner, record, full, ticks, frames, hidden))
                accepted.append(row)
            elif "check" in row:
                raise ValueError("More than one observation assigned to a single target")
    matched = assign_donors(accepted)
    by_key = {row["key"]: row for row in accepted}
    for row in accepted:
        donor = matched.get(row["key"])
        row["donor"] = donor
        if donor is not None:
            scores = row["scores"]
            other = by_key[donor]["scores"]
            scores["shuffled"] = scores["text"] + (other["hidden"] - other["text"])
    return all_rows, accepted, planner.base.threshold


def panel(rows, threshold, arms=ARMS):
    y = np.array([r["target"] for r in rows])
    scores = {k: np.array([r["scores"][k] for r in rows]) for k in arms}
    flags = {k: z >= threshold for k, z in scores.items()}
    targets = {name: ranking(y, z) | decisions(y, flags[name]) for name, z in scores.items()}
    comparisons = {
        "hidden_vs_" + k: paired_ap(rows, y, z, scores["hidden"])
        | count_actions(y, flags[k], flags["hidden"])
        for k, z in scores.items()
        if k not in ("hidden", "missing")
    }
    return {
        "n": len(rows),
        "positive": int(y.sum()),
        "usable": sum(r["usable"] for r in rows),
        "metrics": targets,
        "comparisons": comparisons,
    }


def recognition(rows):
    source = [tokens(r["reference_words"]) for r in rows]
    total = sum(map(len, source))
    result = {}
    for field in ("text", "reference_text"):
        recognized = [tokens(r[field]) for r in rows]
        distances = [Levenshtein.distance(a, b) for a, b in zip(source, recognized, strict=True)]
        result[field] = {
            "word_error_rate": sum(distances) / total,
            "exact": distances.count(0),
            "question_mark": sum("?" in r[field] for r in rows),
        }
    return result | {
        "single_endpoint": len(rows),
        "words": total,
        "token_changes": sum(tokens(r["text"]) != tokens(r["reference_text"]) for r in rows),
        "mark_changes": sum(("?" in r["text"]) != ("?" in r["reference_text"]) for r in rows),
    }


def crossed_panel(rows, threshold):
    paired = [r for r in rows if "exact_asr_hidden" in r["scores"]]
    arms = (
        "text",
        "hidden",
        "reference_slice",
        "exact_asr_text",
        "exact_asr_hidden",
        "exact_asr_reference_slice",
    )
    if not paired:
        return {"n": 0}
    result = panel(paired, threshold, arms)
    y = np.array([r["target"] for r in paired])
    for a, b in (
        ("exact_asr_hidden", "exact_asr_reference_slice"),
        ("reference_slice", "exact_asr_reference_slice"),
    ):
        first, second = (np.array([r["scores"][k] for r in paired]) for k in (a, b))
        result["comparisons"][a + "_vs_" + b] = paired_ap(paired, y, second, first) | count_actions(
            y, second >= threshold, first >= threshold
        )
    return result


def report(out, rows):
    if json.loads(CROSS.read_text())["primary_sha256"] != digest(PROTOCOL):
        raise ValueError("Crossed diagnostic and original protocol differ")
    samples, accepted, threshold = evaluate(out, rows)
    active = [r for r in accepted if r["active"]]
    matched = [r for r in accepted if r["donor"] is not None]
    subset = [r for r in accepted if paired(r["key"])]
    guard = [r for r in accepted if r["protected_reference"]]
    extra = [r["encoded_ticks"] - r["check"]["encoded_ticks"] for r in accepted]
    if any(n < 0 for n in extra):
        raise ValueError("Unaccounted hidden steps")
    checks = [r["check"] for r in accepted]
    margins = [(c["encoded_ticks"] - c["speech_ticks"]) * 80 for c in checks]
    values = {
        "protocol_sha256": digest(PROTOCOL),
        "cross_protocol_sha256": digest(CROSS),
        "recognizer": json.loads((out / "recognizer.json").read_text()),
        "coverage": {
            "clips": len(samples),
            "positive": sum(r["target"] for r in samples),
            "endpoints": dict(Counter(r["endpoints"] for r in samples)),
            "nonempty_endpoints": dict(Counter(r["recognized"] for r in samples)),
            "accepted": len(accepted),
            "accepted_positive": sum(r["target"] for r in accepted),
            "accepted_evidence": dict(Counter(c["evidence"] for c in checks)),
            "protected_reference": len(guard),
            "new_hints_on_protected_reference": sum(
                r["active"] and r["scores"]["hidden"] >= threshold > r["scores"]["text"] for r in guard
            ),
        },
        "network": {
            "ticks_all": sum(r["encoded_ticks"] for r in samples),
            "ticks_in_accepted_streams": sum(c["encoded_ticks"] for c in checks),
            "accepted_with_additional_vad_segments": sum(n > 0 for n in extra),
            "extra_ticks": sum(extra),
            "ticks_repeated_in_analysis": 0,
            "action_mismatches": 0,
            "weak_or_missing_changes": 0,
            "ms_excluded_from_planner_p10_p50_p90": np.percentile(margins, [10, 50, 90]).tolist(),
        },
        "same_whisper_recognizer": recognition(subset) | {"selected": sum(paired(r["key"]) for r in samples)},
        "crossed_asr_and_acoustics": crossed_panel(subset, threshold),
        "mark_or_hint": panel(accepted, threshold),
        "eligible_without_mark": panel(active, threshold),
        "matched_speaker_and_word_count": panel(
            matched, threshold, ("text", "contour", "shuffled", "hidden")
        ),
    }
    write_lines(out / "accepted.jsonl", accepted)
    values["accepted_sha256"] = digest(out / "accepted.jsonl")
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    cpu()
    with threadpool_limits(limits=1):
        summary = report(args.data, inventory()[0])
        write(args.out, summary)
        print(summary["coverage"])
        print(summary["mark_or_hint"]["comparisons"])
