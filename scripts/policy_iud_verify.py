import argparse
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np

from policy_iud import EXP, METADATA, SOURCE, WORK, check, read, save, sha, stamp
from policy_iud.catalog import bound, template, words
from policy_iud.options import CHOICES, KEY, REQUESTS, TRAIN, checked
from policy_iud.protocol import DESIGN, SCORES, SEAL, committed

OUT = WORK / "study"
PROOF = EXP / "crosscheck.json"


def reconstruct(ids):
    _, matrix, common = bound()
    raw = {r["id"]: r for r in read(SOURCE / PurePosixPath(METADATA).name)}
    choices, requests = checked(CHOICES), checked(REQUESTS)
    published = {"fit": checked(TRAIN), **checked(KEY)}
    positions = {key: i for i, key in enumerate(ids)}
    result = {}
    for name, rows in matrix.items():
        cases = defaultdict(dict)
        for actor, instruction, ordinal, key in rows:
            reference = words(common[instruction])
            word_id = stamp(reference)
            if requests[key] != word_id:
                raise ValueError("Unmatched transcript")
            options = [words(r["plan"]) for r in choices[word_id]["options"]]
            target = words(raw[instruction]["prosody_clarification"][ordinal - 1]["interpretation"])
            index = options.index(target)
            group = (stamp(actor), stamp(template(common[instruction])), word_id)
            if published[name][key] != dict(speaker=group[0], family=group[1], word_id=word_id, correct=index):
                raise ValueError("Target or source mismatch")
            if index in cases[group]:
                raise ValueError("Duplicate alternative")
            cases[group][index] = positions[key]
        result[name] = [(group, c[0], c[1]) for group, c in sorted(cases.items())]
    locations = sorted(i for rows in result.values() for _, a, b in rows for i in (a, b))
    if locations != list(range(len(ids))):
        raise ValueError("Incomplete pair coverage")
    for pos in (0, 1, 2):
        if {r[pos] for r, _, _ in result["fit"]} & {r[pos] for r, _, _ in result["blind"]}:
            raise ValueError("Training overlap")
    return result


def pair_event(a, b, valid_a, valid_b):
    left = int(valid_a and a >= -1e-9)
    right = int(valid_b and b < -1e-9)
    both_seen = int(valid_a and valid_b)
    tied = int(both_seen and abs(a - b) <= 1e-9)
    credit = .5 if tied else int(both_seen and a > b)
    return left * right, credit, left + right, both_seen, tied


def check_cv(ids, groups, margins, seal, recipe):
    history = read(OUT / "selection.json")
    check(OUT / "selection.json", seal["audit"])
    check(OUT / "crossfit.npz", seal["cv"])
    positions = {k: i for i, k in enumerate(history["order"])}
    seen = []
    for fold in history["crossed_folds"]:
        train, held = set(fold["train"]), set(fold["held"])
        seen.extend(held)
        eligible = [{}, {}]
        for fields, a, b in groups:
            u, v = positions[ids[a]], positions[ids[b]]
            if (u in train) != (v in train) or (u in held) != (v in held):
                raise ValueError("Separated mates")
            for area, affected in zip(eligible, (train, held), strict=True):
                if u in affected:
                    area[fields] = True
        for k in (0, 1):
            if {x[k] for x in eligible[0]} & {x[k] for x in eligible[1]}:
                raise ValueError("Held family or actor in training")
    if sorted(seen) != list(range(len(positions))):
        raise ValueError("Incomplete cross-fitting")
    settings = [(m, l) for m in recipe["objectives"] for l in recipe["lambda"]]
    utilities = {}
    with np.load(OUT / "crossfit.npz", allow_pickle=False) as archive:
        for key, chosen in seal["train_metric"].items():
            predicted = archive[key]
            scores = []
            for column in range(len(settings)):
                by_family = defaultdict(list)
                for (_, family, _), a, b in groups:
                    u, v = positions[ids[a]], positions[ids[b]]
                    event = pair_event(
                        predicted[u, column], predicted[v, column],
                        margins["shared__status"][a] == "ok", margins["shared__status"][b] == "ok",
                    )
                    by_family[family].append((event[0] + event[1]) / 2)
                scores.append(np.mean([np.mean(by_family[k]) for k in sorted(by_family)]))
            if not np.allclose(scores, history["arms"][key]["grid"], atol=1e-12, rtol=0):
                raise ValueError("Incorrect validation grid")
            selected = settings[scores.index(max(scores))]
            if selected != (chosen["objective"], chosen["lambda"]) or abs(max(scores) - chosen["utility"]) > 1e-12:
                raise ValueError("Incorrect frozen parameter")
            utilities[key] = max(scores)
    for name in ("contender", "comparator"):
        if max(recipe[name + "s"], key=utilities.get) != seal[name]:
            raise ValueError("Trial selection mismatch")
    return len(settings) * len(utilities)


def recompute(table, arms, expected, target, seed):
    status, keys = arms.pop("status"), arms.pop("keys")
    half = np.random.default_rng(seed + 2).permutation(len(table)) < len(table) // 2
    tally = {}
    for name, recorded in expected.items():
        events = []
        for i, (group, a, b) in enumerate(table):
            valid_a = status[a] == "ok" and keys[a] == group[2]
            valid_b = status[b] == "ok" and keys[b] == group[2]
            if name in ("exchange_clock", "exchange_rest"):
                x, y = arms["component_clock"], arms["component_rest"]
                if name == "exchange_rest":
                    x, y = y, x
                values = x[b] + y[a], x[a] + y[b]
            elif name in ("within_pair_exchange", "balanced_independent_exchange"):
                if name == "within_pair_exchange" or half[i]:
                    a, b = b, a
                    valid_a, valid_b = valid_b, valid_a
                values = arms[target][a], arms[target][b]
            else:
                values = arms[name][a], arms[name][b]
            events.append(pair_event(*values, valid_a, valid_b))
        measured = list(map(sum, zip(*events, strict=True)))
        if measured != recorded:
            raise ValueError(f"Incorrect aggregate for {name}")
        tally[name] = events
    return tally


def crosscheck():
    committed(SEAL)
    committed(SCORES)
    results, seal, recipe = read(SCORES), read(SEAL), read(DESIGN)
    check(SEAL, results["seal"])
    check(OUT / "margins.npz", seal["margins"])
    with np.load(OUT / "margins.npz", allow_pickle=False) as data:
        ids = data["id"].tolist()
        margins = {k: data[k] for k in data.files if k != "id"}
    groups = reconstruct(ids)
    grid = check_cv(ids, groups.pop("fit"), margins, seal, recipe["estimation"])
    count = 0
    disagreements = {}
    for split, table in groups.items():
        for condition, recorded in results["held"][split]["conditions"].items():
            prefix = condition + "__"
            by_arm = {k[len(prefix):]: x for k, x in margins.items() if k.startswith(prefix)}
            if by_arm["words"].any() or by_arm["drop_all_acoustic_input"].any():
                raise ValueError("Static or ablated scores nonzero")
            totals = recompute(table, by_arm, recorded["arms"], seal["contender"], recipe["estimation"]["seed"])
            count += len(totals)
            if split == "blind":
                a, b = totals[seal["contender"]], totals[seal["comparator"]]
                disagreements[condition] = {
                    "contender_only": sum(x[0] > y[0] for x, y in zip(a, b, strict=True)),
                    "comparator_only": sum(x[0] < y[0] for x, y in zip(a, b, strict=True)),
                    "different_order_credit": sum(x[1] != y[1] for x, y in zip(a, b, strict=True)),
                    "guided_gamma_different_margins": int(sum(
                        by_arm["guided"][i] != by_arm["gamma"][i] for _, u, v in table for i in (u, v)
                    )),
                }
    return {
        "method": sha(Path(__file__)), "seal": sha(SEAL), "scores": sha(SCORES),
        "recordings": len(ids), "source_targets_from_original_interpretation_words": True,
        "cross_validation_candidates_recounted": grid, "held_aggregate_rows_recounted": count,
        "held_columns_checked": ["both", "order", "correct", "coverage", "tie"],
        "primary_disagreements": disagreements,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("freeze", "verify"))
    args = parser.parse_args()
    proof = crosscheck()
    if args.operation == "freeze":
        save(PROOF, proof)
    if read(PROOF) != proof:
        raise ValueError("Changed countercheck")
    print(proof)


if __name__ == "__main__":
    main()
