from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from fractions import Fraction
from math import comb
from pathlib import Path
from statistics import mean

from reasoning_contrast_offer_recount import BASE, checksum, document, require, stream


def allocation(scores, quota):
    ranked = sorted(scores)
    require(0 <= quota <= len(ranked), "Invalid ask budget")
    boundary = ranked[max(0, quota - 1)]
    return boundary, ranked.count(boundary), quota - ranked.index(boundary)


def prescribed(population, draw, include, exclude):
    rest = population - include - exclude
    k = draw - include
    if not 0 <= k <= rest:
        return Fraction(0)
    return Fraction(comb(rest, k), comb(population, draw))


def answered(action):
    return action not in {"recap", "defer"}


def fixed_budget(trials):
    quota = sum(answered(row["adaptive"]) for _, row in trials.values())
    admitted = [score for score, row in trials.values() if answered(row["always"])]
    cutoff, ties, choose = allocation(admitted, quota)
    hit = extra = wrong = agree = Fraction(0)
    patterns = defaultdict(Counter)
    for (group, role, doubt), (score, row) in trials.items():
        bucket = patterns[group]
        if not answered(row["always"]):
            bucket["invalid"] += 1
            continue
        p = Fraction(choose, ties) if score == cutoff else Fraction(int(score < cutoff))
        agree += p if answered(row["adaptive"]) else 1 - p
        if not doubt:
            extra += p
        elif row["always"] == role:
            hit += p
        else:
            wrong += p
            bucket["invalid"] += 1
        if score == cutoff:
            bucket["include" if doubt else "exclude"] += 1
        elif (score < cutoff) != doubt:
            bucket["invalid"] += 1
    matched = sum(
        prescribed(ties, choose, b["include"], b["exclude"])
        for b in patterns.values()
        if not b["invalid"]
    )
    require(hit + wrong + extra == quota, "Unmatched budget")
    return {
        "opportunities": len(admitted),
        "questions": quota,
        "boundary": cutoff,
        "tied": ties,
        "draw": choose,
        "expected": {
            k: round(float(value), 4)
            for k, value in {
                "strict": len(admitted) // 2 + hit - extra,
                "all_four": matched,
                "resolved": len(trials) // 2 + hit,
                "right": hit,
                "wrong": wrong,
                "unnecessary": extra,
                "same_as_ranker_when_eligible": agree,
            }.items()
        },
    }


def inspect():
    inputs = json.loads(document("inputs").read_text())["hashes"]
    outcomes = json.loads(document("outcomes").read_text())["hashes"]
    lock = json.loads(document("lock").read_text())
    require(
        checksum(document("inputs")) == lock["inputs"]
        and checksum(document("outcomes")) == lock["outcomes_manifest"],
        "Changed sample",
    )
    trials = {"raw": {}, "spoken": {}}
    predictions = iter(stream(BASE / "predictions.jsonl", lock["predictions"]))
    distribution = {}
    for split in ("train", "development", "hold"):
        filename = split + ".jsonl"
        inputs_stream = stream(BASE / "inputs" / filename, inputs[filename])
        targets = stream(BASE / "outcomes" / filename, outcomes[filename])
        cues = defaultdict(dict)
        for x, y in zip(inputs_stream, targets, strict=True):
            require(x["id"] == y["id"], "Misaligned labels")
            if split == "hold":
                prediction = next(predictions)
                require(x["id"] == prediction["id"], "Misaligned predictions")
            if y["panel"] not in trials:
                continue
            doubt = y["condition"] == "doubt"
            score = x["cue"]["three"]
            key = (*y["stimulus"], y["cue_group"])
            require(
                cues[key].setdefault(doubt, score) == score,
                "Inconsistent replicated cue",
            )
            if split == "hold":
                trials[y["panel"]][(y["group"], y["role"], doubt)] = (
                    score,
                    prediction["responses"],
                )
        distribution[split] = {
            "stimulus_and_triplet_pairs": len(cues),
            "confident_mean": round(mean(pair[False] for pair in cues.values()), 4),
            "doubtful_mean": round(mean(pair[True] for pair in cues.values()), 4),
            "correct_order": sum(pair[False] > pair[True] for pair in cues.values()),
            "reversed": sum(pair[False] < pair[True] for pair in cues.values()),
            "tied": sum(pair[False] == pair[True] for pair in cues.values()),
        }
    require(next(predictions, None) is None, "Trailing predictions")
    require(
        trials["raw"].keys() == trials["spoken"].keys(),
        "Only compare identical decision sets",
    )
    flips = Counter()
    for key, (cue, original) in trials["raw"].items():
        alternate, readout = trials["spoken"][key]
        require(cue == alternate, "Observable cue changed")
        for arm, answer in original.items():
            flips[arm] += answer != readout[arm]
    return {
        "scope": "post_release_frozen_decisions_only_no_fitting",
        "results_sha256": checksum(document("results")),
        "script": checksum(Path(__file__)),
        "budget": "same_eligible_histories_and_question_count_lowest_three_person_certainty_uniform_ties_without_replacement",
        "expected_scalar_baseline": {
            panel: fixed_budget(v) for panel, v in trials.items()
        },
        "paired_prior_renderings": {"turns": len(trials["raw"]), "action_flips": flips},
        "cue_distribution_distinct_triplet_stimuli": distribution,
    }


if __name__ == "__main__":
    result = inspect()
    target = document("sensitivity")
    if target.exists():
        previous = json.loads(target.read_text())
        del previous["created"]
        require(result == previous, "Different sensitivity figures")
    else:
        result["created"] = datetime.now(UTC).isoformat(timespec="seconds")
        target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result))
