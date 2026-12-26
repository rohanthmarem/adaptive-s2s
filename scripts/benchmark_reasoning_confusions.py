import argparse
import ast
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

from benchmark_reasoning import EXPERIMENT, describe_us, digest, source_hashes
from benchmark_reasoning_numeric import (
    count,
    evaluation_path,
    grade,
    run_arm,
    signature,
)
from reasoning_confusions import Channel, gated, retention_threshold
from reasoning_numeric_references import PUBLIC, clean_test_csv, labeled_question

from inkling_duplex.reasoning_numeric import plan_numeric

PROTOCOL = EXPERIMENT / "confusion_protocol.json"
SPEC = json.loads(PROTOCOL.read_text())
FOLDS = SPEC["grouping"]["folds"]
PRIMARY = SPEC["assumptions"]["primary_retention"]
BUDGETS = SPEC["assumptions"]["retention"]
METHODS = ("length", "token", "context", "shuffle")


def fetch(part):
    rows = clean_test_csv(part)
    if len(rows) != part["rows"]:
        raise ValueError("Wrong transcript count")
    if "speakers" in part and len({r["speakerId"] for r in rows}) != part["speakers"]:
        raise ValueError("Incomplete speakers")
    return rows


def utterance(row):
    return " ".join(row["transcription"].lower().split())


def speaker_map(rows):
    seed = SPEC["grouping"]["seed"]
    labels = {r["speakerId"] for r in rows}
    return {
        speaker: i
        for i, speaker in enumerate(sorted(labels, key=lambda s: sha256(f"{seed} {s}".encode()).digest()))
    }


def split(rows, speakers, fold):
    def partition(row):
        return speakers[row["speakerId"]] % FOLDS

    calibration = (fold + 1) % FOLDS
    test = [r for r in rows if partition(r) == fold]
    excluded = set(map(utterance, test))
    cal = [r for r in rows if partition(r) == calibration and utterance(r) not in excluded]
    excluded.update(map(utterance, cal))
    train = [r for r in rows if partition(r) not in (fold, calibration) and utterance(r) not in excluded]
    for key in [utterance, lambda r: r["speakerId"]]:
        sets = [set(map(key, d)) for d in (train, cal, test)]
        if len(set.union(*sets)) != sum(map(len, sets)):
            raise ValueError("Non-disjoint groups")
    return train, cal, test


def components(models, t):
    trained, shuffled = models
    return {
        "length": trained.risk(t, "length"),
        "token": trained.risk(t, "token"),
        "context": trained.risk(t),
        "shuffle": shuffled.risk(t),
    }


def cutoffs(models, rows):
    scores = []
    for r in rows:
        t = r["asr_transcription"]
        if (plan := plan_numeric(t)) and plan.action == "answer":
            scores.append(components(models, t))
    return len(scores), {
        m: {k: retention_threshold([s[m] for s in scores], k) for k in BUDGETS} for m in METHODS
    }


@dataclass(frozen=True)
class Direct:
    speaker: int
    fold: int
    correct: bool
    novel: bool
    scores: dict
    kept: dict
    oracle: bool


def grouped(rows, attr):
    groups = defaultdict(list)
    for r in rows:
        groups[getattr(r, attr)].append(r)
    return groups


def auc(rows, method):
    pairs = 0
    wins = 0
    for group in grouped(rows, "fold").values():
        good = [r.scores[method] for r in group if r.correct]
        errors = [r.scores[method] for r in group if not r.correct]
        pairs += len(good) * len(errors)
        wins += sum(float(e > c) + 0.5 * (e == c) for e in errors for c in good)
    return {"pairs": pairs, "weighted_auc": round(wins / pairs, 6) if pairs else None}


def outcome(rows, kept):
    retain = [r for r in rows if kept(r)]
    wrong = sum(not r.correct for r in rows)
    remaining = sum(not r.correct for r in retain)
    expected = sum(
        sum(not r.correct for r in g) * sum(kept(r) for r in g) / len(g)
        for g in grouped(rows, "fold").values()
    )
    return {
        "direct": len(retain),
        "correct": len(retain) - remaining,
        "wrong": remaining,
        "flagged_errors": wrong - remaining,
        "correct_replies_lost": len(rows) - len(retain) - wrong + remaining,
        "error_rate": round(remaining / len(retain), 6) if retain else None,
        "retained": round(len(retain) / len(rows), 6) if rows else None,
        "expected_wrong_if_random_same_size_by_fold": round(expected, 4),
    }


def speaker_bootstrap(rows, n_speakers):
    spec = SPEC["speaker_bootstrap"]
    rng = random.Random(spec["seed"])
    points = []
    by_group = grouped(rows, "speaker")
    for speaker in range(n_speakers):
        group = by_group[speaker]
        retained = [r for r in group if r.kept["context", PRIMARY]]
        points.append(
            (
                len(group),
                sum(not r.correct for r in group),
                len(retained),
                sum(not r.correct for r in retained),
            )
        )
    changes = []
    for _ in range(spec["samples"]):
        selected = rng.choices(points, k=n_speakers)
        n, bad, kept, errors = map(sum, zip(*selected, strict=True))
        if kept:
            changes.append(100 * (bad / n - errors / kept))
    changes.sort()
    return {
        "n_speakers": n_speakers,
        "with_direct": sum(bool(g[0]) for g in points),
        "with_errors": sum(bool(g[1]) for g in points),
        "replicates": len(changes),
        "error_rate_reduction_pp_95": [
            round(changes[i], 4) for i in (int(len(changes) * 0.025), int(len(changes) * 0.975) - 1)
        ]
        if changes
        else None,
    }


def summary(rows, n_speakers):
    return {
        "single_best": outcome(rows, lambda r: True),
        "oracle_alternative": outcome(rows, lambda r: r.oracle),
        "models": {
            m: {
                "within_fold": auc(rows, m),
                "retention": {
                    str(k): outcome(rows, lambda r, method=m, budget=k: r.kept[method, budget])
                    for k in BUDGETS
                },
            }
            for m in METHODS
        },
        "primary_uncertainty": speaker_bootstrap(rows, n_speakers),
    }


def change(item):
    decoded = signature("numeric", item.text)
    if not decoded or item.slots[0] != decoded[0]:
        return "operation_or_intent"
    if item.slots[0] == "convert" and item.slots[2:] != decoded[2:]:
        return "unit"
    numerical = (1,) if item.slots[0] == "convert" else (1, 2)
    different = [i for i in numerical if decoded[i] != item.slots[i]]
    if any((decoded[i] < 0) != (item.slots[i] < 0) for i in different):
        return "changed_sign"
    if not different:
        return "unscored_or_output"
    return "one_amount" if len(different) == 1 else "both_amounts"


def heldout(test, speakers, fold, prior, models, thresholds, counts, durations, errors):
    direct = []
    for i, r in enumerate(test):
        t = r["asr_transcription"]
        start = perf_counter_ns()
        plan = plan_numeric(t)
        durations["ungated"].append(perf_counter_ns() - start)
        start = perf_counter_ns()
        decision = gated(models[0], thresholds["context"][PRIMARY], t)
        durations["gated"].append(perf_counter_ns() - start)
        item = labeled_question(i, t, ast.literal_eval(r["semantics"]))
        novel = utterance(r) not in prior
        original = replace(item, text=r["formatted_transcription"])
        category = "control" if item.kind == "control" else "target"
        recognized = grade(item, "numeric", plan)
        if recognized not in ("deferred", "clarified", "correct"):
            errors[change(item)] += 1
        frozen_asr = grade(item, *run_arm("frozen", item.text))
        frozen_clean = grade(original, *run_arm("frozen", original.text))
        for pop in ("all", "novel") if novel else ("all",):
            for mode, label in (
                ("clean", grade(original, "numeric", plan_numeric(original.text))),
                ("asr", recognized),
                ("frozen_asr", frozen_asr),
                ("frozen_clean", frozen_clean),
                ("guarded", grade(item, "numeric", decision)),
            ):
                count(counts[pop][mode][category], label)
                count(counts[pop][mode][item.intent], label)
        if not plan or plan.action != "answer":
            if decision != plan:
                raise ValueError("Gate changed a non-answer")
            continue
        oracle = plan_numeric(t, alternatives=[original.text])
        risk = components(models, t)
        kept = {(m, k): risk[m] <= thresholds[m][k] for m in METHODS for k in BUDGETS}
        if (decision == plan) != kept["context", PRIMARY]:
            raise ValueError("Changed unflagged answer")
        direct.append(
            Direct(
                speakers[r["speakerId"]],
                fold,
                grade(item, "numeric", plan) == "correct",
                novel,
                risk,
                kept,
                bool(oracle and oracle.action == "answer"),
            )
        )
    return direct


def clean_only(rows):
    groups = defaultdict(Counter)
    for i, r in enumerate(rows):
        item = labeled_question(i, r["transcription"], ast.literal_eval(r["semantics"]))
        label = grade(item, "numeric", plan_numeric(item.text))
        count(groups["target" if item.kind != "control" else "control"], label)
        count(groups[item.intent], label)
    return groups


def analyze(*, replay=False):
    prior = json.loads((EXPERIMENT / "numeric_external.json").read_text())
    if not replay and prior["source"]["reasoning_numeric.py"] != source_hashes()["reasoning_numeric.py"]:
        raise ValueError("Parser changed. Use --replay for a separate post-freeze evaluation.")
    rows = fetch(SPEC["source"])
    clean = fetch(SPEC["clean_only"])
    previous = fetch(PUBLIC["timers"])
    sets = [{r["speakerId"] for r in panel} for panel in (rows, clean, previous)]
    if len(set.union(*sets)) != sum(map(len, sets)):
        raise ValueError("Speaker overlap")
    old_text = set(map(utterance, previous))
    persons = speaker_map(rows)
    direct = []
    folds = []
    errors = Counter()
    counts = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    durations = defaultdict(list)
    for fold in range(FOLDS):
        train, cal, test = split(rows, persons, fold)
        pairs = [(r["formatted_transcription"], r["asr_transcription"]) for r in train]
        strength = SPEC["assumptions"]["smoothing_strength"]
        models = (
            Channel.train(pairs, strength),
            Channel.train(pairs, strength, shuffle=SPEC["grouping"]["seed"] + fold),
        )
        n, thresholds = cutoffs(models, cal)
        selected = heldout(test, persons, fold, old_text, models, thresholds, counts, durations, errors)
        direct.extend(selected)
        folds.append(
            {
                "index": fold,
                "train": len(train),
                "calibration": len(cal),
                "test": len(test),
                "eligible_calibration": n,
                "extra_exclusions": len(rows) - len(train) - len(cal) - len(test),
                "cutoffs": thresholds,
                "test_correct": sum(r.correct for r in selected),
                "test_direct": len(selected),
            }
        )
    if sum(f["test"] for f in folds) != len(rows):
        raise ValueError("Not all examples scored")
    return {
        "post_freeze_replay": replay,
        "protocol": digest(PROTOCOL),
        "implementation": digest(Path(__file__)),
        "training": digest(Path(__file__).with_name("reasoning_confusions.py")),
        "source": source_hashes(),
        "folds": folds,
        "asr_error_groups": errors,
        "counts": counts,
        "timing": {k: describe_us(v) for k, v in durations.items()},
        "all": summary(direct, len(persons)),
        "novel": summary([r for r in direct if r.novel], len(persons)),
        "additional_clean_no_asr": clean_only(clean),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true", required=True)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    path = evaluation_path("confusion", args.replay, args.output)
    result = analyze(replay=args.replay)
    path.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    for cohort in ("all", "novel"):
        print(cohort, result["counts"][cohort]["asr"], result[cohort]["primary_uncertainty"])
        for m, details in result[cohort]["models"].items():
            print(m, details["within_fold"], details["retention"][str(PRIMARY)])
    print(result["timing"], result["additional_clean_no_asr"])


if __name__ == "__main__":
    main()
