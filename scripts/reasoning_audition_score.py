import csv
import math
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product

import numpy as np

from inkling_duplex.reasoning_audition import GOAL_COLUMNS, ORDINARY, commands
from scripts.reasoning_audition_data import RAV
from scripts.reasoning_audition_design import (
    ACTED, FOIL, HELD_LINES, VALUES, crema_grid, rav_grid, verify_design,
)
from scripts.reasoning_audition_predict import canonical, replay, seal_controls
from scripts.reasoning_gain_store import check, digest


def exact_flip(differences):
    n = len(differences)
    check(5 <= n <= 18 and all(type(d) is Fraction for d in differences), "Paired actor input")
    scale = math.lcm(*(v.denominator for v in differences))
    integers = [int(v * scale) for v in differences]
    total = sum(integers)
    subsets = [0]
    for value in integers:
        subsets += [v + value for v in subsets]
    sums = np.array(subsets, dtype=object)
    count = 2 ** n
    one = int(np.sum(sums <= 0))
    two = int(np.sum((sums <= min(0, total)) | (sums >= max(0, total))))
    multiplier = math.lcm(*range(1, n + 1))
    factors = np.array([multiplier // i.bit_count() for i in range(1, count)], dtype=object)
    k = count // 20 - 1
    boundary = np.partition(sums[1:] * factors, k)[k]
    lower = Fraction(int(boundary), multiplier * scale)
    return {
        "actors": n, "assignments": count, "delta": float(Fraction(total, n * scale)),
        "one_sided_count": one, "two_sided_count": two, "one_sided": one / count,
        "two_sided": two / count, "lower95": float(lower), "strictly_positive": lower > 0,
    }


def crema_votes(rows, names):
    selected = {name.removeprefix("cremad_"): name for name in names}
    check(len(selected) == len(names) and all(k.startswith("cremad_") for k in names), "CREMA identity")
    result = {}
    for row in rows:
        stem = row["fileName"]
        if stem not in selected or int(row[""]) // 100000 != 1:
            continue
        name = selected[stem]
        vector = np.array([int(row[k[0]]) for k in ACTED], np.int64)
        count = int(row["numResponses"])
        check(name not in result and vector.min() >= 0 and count > 0 and vector.sum() == count, "Voice tally")
        fractions = tuple(Fraction(int(row[key]), count) for key in ("N", "H", "S", "A"))
        result[name] = (vector / count, fractions)
    check(set(result) == set(names), "Missing voice-only response")
    return result


def rav_votes(rows, names, mapping, none, encode):
    result = {}
    check(set(rows) == set(names) and len(rows) == len(names), "RAVDESS vote inventory")
    check(len(mapping["indices"]) == 8 and sorted(mapping["indices"]) == list(range(8)) and none == 9, "Vote key")
    for name in names:
        responses = rows[name]
        check(len(responses) == 10, "Expected ten judgments")
        votes = np.asarray([8 if v is None else v for v in encode(responses, mapping)], np.int64)
        check(votes.shape == (10,) and votes.min() >= 0 and votes.max() <= 8, "Response range")
        vector = np.bincount(votes, minlength=9) / 10
        count = Counter(mapping["indices"][item - 1] for item in responses if item != none)
        fractions = tuple(Fraction(count[label], 10) for label in (4, 3, 5, 0))
        result[name] = (vector, fractions)
    return result


def source_votes(custody):
    from scripts import v6_perceived_strength_data as data
    from scripts import v6_rav_ratings_data as rav

    training = custody["train_names"]
    held = custody["names"]
    crema = [n for n in held if n.startswith("cremad_")]
    official = data.official_names(RAV)
    check(
        len(training) <= 1416 and len(crema) <= 216 and set(official) == set(held) - set(crema)
        and not set(training).intersection(held), "Vote source partition",
    )
    with data.verified(data.CSV).open(newline="") as stream:
        first = crema_votes(csv.DictReader(stream), training + crema)
    check(
        np.allclose(np.stack([first[n][0] for n in training]), custody["train_mass"], rtol=0, atol=1e-7),
        "Postseal training vote mismatch",
    )
    mapping = rav.verified()["scheme"]["validity"]
    labels = rav.unique(rav.speech(data.verified(data.BOOK), rav.CODES["validity_sheet"], set(official)))
    second = rav_votes(labels, official, mapping, rav.CODES["none"], rav.encode)
    all_votes = first | second
    matrix = np.stack([all_votes[n][0][list(GOAL_COLUMNS)] for n in held])
    scalars = [all_votes[n][1] for n in held]
    check(
        np.array_equal(matrix, np.asarray(scalars, np.float64)) and (matrix.sum(1) <= 1.000000001).all(),
        "Scalar audience recount",
    )
    return matrix, scalars


def validate_assignment(custody, index):
    names, actors = custody["names"], custody["actors"]
    crema = sorted(set(actors[:540]))
    check(
        len(crema) == 18 and len(actors) == 690 and all(a.startswith("cremad_") for a in crema)
        and len(set(names)) == len(names), "Actor inventory",
    )
    positions = {name: i for i, name in enumerate(names)}
    expected = [*crema_grid(crema, HELD_LINES[:2]), *rav_grid(RAV)]
    pairs = [[positions.get(a, -1), positions.get(b, -1)] for _, _, a, b in expected]
    check(
        [a for a, _, _, _ in expected] == actors and np.array_equal(pairs, index["pairs"])
        and np.array_equal([HELD_LINES.index(line) for _, line, _, _ in expected], index["line"])
        and {k for pair in pairs for k in pair if k >= 0} == set(range(len(names))),
        "Official pair or speaker order changed",
    )


def verify_predictions(custody, index, queries, key, bank, fitted, original, second, controls):
    replay(original, second, controls)
    validate_assignment(custody, index)
    verify_design(queries, key, index["pairs"], index["line"])
    blind = original["blind"]
    valid = queries["rows"][:, :2].min(1) >= 0
    hard = np.array([3, 0, 0, 1, 0, 2, 0, 0])[bank["y"].argmax(1)]
    check(
        set(blind["native"]) == set(fitted["weights"]) | {"residual_swap"}
        and np.array_equal(blind["present"], valid)
        and np.array_equal(blind["hard"], hard)
        and digest(seal_controls(blind, bank, queries, key)) == digest(original), "Prediction reconstruction",
    )
    for name, item in blind["native"].items():
        check(
            item["raw"].shape == item["unique"].shape == (int(valid.sum()),)
            and item["unique"].dtype == bool and item["raw"].dtype == np.int32
            and (item["raw"] >= 0).all() and (item["raw"] < 248320).all(),
            "Native decision coverage",
        )
        actions = np.full(len(valid), -1, np.int8)
        actions[valid] = commands(np.where(item["unique"], item["raw"], -1), fitted["tokens"])
        check(
            np.array_equal(actions, item["actions"])
            and np.array_equal(canonical(actions, key["inverse"]), original["actions"][name]),
            "Raw token or order audit",
        )


def invalid_reasons(item, present, inverse, part):
    reason = np.zeros(len(present), np.int8)
    reason[~present] = 1
    reason[present] = np.where(
        ~item["unique"], 2, np.where(item["raw"] >= ORDINARY, 3, np.where(item["actions"][present] < 0, 4, 0)),
    )
    group = canonical(reason, inverse)[part]
    check(
        np.array_equal(group != 0, canonical(item["actions"], inverse)[part] < 0),
        "Invalid decision categories",
    )
    return {
        label: int((group == code).sum())
        for code, label in enumerate(("valid", "missing_pair", "tied_max", "special", "other_ordinary"))
    }


def utilities(matrix, pairs):
    n = len(pairs)
    check(
        pairs.shape == (n, 2) and pairs.dtype.kind == "i" and (pairs >= -1).all() and (pairs < len(matrix)).all()
        and matrix.shape == (len(matrix), 4) and np.isfinite(matrix).all() and (matrix >= 0).all()
        and (matrix.sum(1) <= 1.000000001).all(), "Audience matrix bounds",
    )
    present = pairs.min(1) >= 0
    values = np.full((n, 4, 2, 2, 3), -1.0)
    available = matrix[pairs[present]].transpose(0, 2, 1)
    values[present, :, :, 0, :2] = available[:, :, None, :]
    values[present, :, :, 1, :2] = available[:, :, None, ::-1]
    values[present, :, :, :, 2] = np.array(VALUES)[None, None, :, None] / 100
    return values, present


def scores(payoff, choices):
    check(
        choices.dtype.kind == "i" and choices.shape == payoff.shape[:-1]
        and (choices >= -1).all() and (choices <= 2).all(), "Action support",
    )
    take = np.take_along_axis(payoff, np.maximum(choices, 0)[..., None], axis=-1)[..., 0]
    return np.where(choices == -1, -1.0, take)


def recount(pairs, actors, scalar, actions, payoff, results, hard, guard):
    fallback = (Fraction(1, 5), Fraction(3, 5))
    totals = {k: defaultdict(Fraction) for k in actions}
    same_totals = {k: defaultdict(Fraction) for k in actions}
    sizes = Counter()
    same_sizes = Counter()
    for i, (a, b) in enumerate(pairs):
        if not i % 16:
            guard()
        actor = actors[i]
        present = min(a, b) >= 0
        same = present and hard[a] == hard[b]
        for g, c, order in product(range(4), range(2), range(2)):
            index = (i, g, c, order)
            earlier, current = (b, a) if order else (a, b)
            options = (scalar[earlier][g], scalar[current][g], fallback[c]) if present else (-1, -1, -1)
            check(tuple(map(float, options)) == tuple(payoff[index]), "Official payoff mismatch")
            sizes[actor] += 1
            if same:
                same_sizes[actor] += 1
            for arm, commands_ in actions.items():
                command = int(commands_[index])
                value = options[command] if command in (0, 1, 2) else -1
                check(
                    (present or command == -1) and float(value) == results[arm][index],
                    "Independent scalar decision mismatch",
                )
                totals[arm][actor] += value
                if same:
                    same_totals[arm][actor] += value
    check(len(sizes) == 23 and set(sizes.values()) == {480}, "Actor support")
    return {
        k: {
            "grid": {a: total / sizes[a] for a, total in totals[k].items()},
            "same_hard": {a: total / same_sizes[a] for a, total in same_totals[k].items()},
        }
        for k in actions
    }


def summary(values, actors, mask):
    chosen = np.broadcast_to(mask, values.shape)
    present = chosen.reshape(len(actors), -1).any(1)
    group = np.unique(actors[present])
    estimates = [float(values[chosen & (actors == actor)[:, None, None, None]].mean()) for actor in group]
    return {
        "actors": len(group), "support": int(chosen.sum()), "mean": float(np.mean(estimates)) if estimates else None,
    }


def switched(payoff, action, by_goal):
    best = payoff.argmax(-1)
    unique = (payoff == payoff.max(-1, keepdims=True)).sum(-1) == 1
    if by_goal:
        other = best[:, FOIL]
        matched = unique & unique[:, FOIL] & (best != other)
        matched[:, 2:] = False
        changed = action[:, FOIL]
    else:
        other = best[:, :, ::-1]
        matched = unique & unique[:, :, ::-1] & (best != other)
        matched[:, :, 1] = False
        changed = action[:, :, ::-1]
    correct = matched & (action == best) & (changed == other)
    both_valid = matched & (action >= 0) & (changed >= 0)
    return {
        "eligible": int(matched.sum()), "both_valid": int(both_valid.sum()),
        "changed": int(((action != changed) & both_valid).sum()), "both_correct": int(correct.sum()),
    }


def describe(result, action, actors, masks, payoff):
    peak = payoff.max(-1)
    available = masks["available"]
    optimal = available & (result == peak)
    invalid = action < 0
    valid_count = int(np.broadcast_to(available, invalid.shape).sum())
    return {
        "payoff": {name: summary(result, actors, mask) for name, mask in masks.items()},
        "invalid_count": int(invalid.sum()), "invalid_rate": float(invalid.mean()),
        "invalid_available": int((invalid & available).sum()), "decisions_available": valid_count,
        "actions": [int((action == i).sum()) for i in range(3)],
        "optimal": int(optimal.sum()), "both_orders_optimal": int(optimal.all(-1).sum()),
        "both_orders_denominator": int(action.size // 2),
        "goal_switch": switched(payoff, action, True), "cost_switch": switched(payoff, action, False),
    }


def panel_score(arms, results, exact, pairs, actors, hard, payoff, present, infer, guard):
    n = len(actors)
    check(n == (540 if infer else 150) and len(set(actors)) == (18 if infer else 5), "Panel denominator")
    same = np.zeros(n, bool)
    same[present] = hard[pairs[present, 0]] == hard[pairs[present, 1]]
    peak = payoff.max(-1)
    masks = {
        "grid": True, "available": present[:, None, None, None],
        "same_hard": same[:, None, None, None], "different_hard": (present & ~same)[:, None, None, None],
        "earlier_first": np.arange(2) == 0, "current_first": np.arange(2) == 1,
        "ties": ((payoff == peak[..., None]).sum(-1) > 1) & present[:, None, None, None],
    }
    masks.update({f"goal_{i}": np.arange(4)[None, :, None, None] == i for i in range(4)})
    masks.update({f"points_{v}": np.arange(2)[None, None, :, None] == i for i, v in enumerate(VALUES)})
    metrics = {}
    for arm, choice in arms.items():
        guard()
        metrics[arm] = describe(results[arm], choice, actors, masks, payoff)
    comparison = {}
    for arm in sorted(set(arms) - {"full"}):
        guard()
        diff = results["full"] - results[arm]
        detail = {k: summary(diff, actors, masks[k]) for k in ("grid", "same_hard", "earlier_first", "current_first")}
        paired = {}
        for split in ("grid", "same_hard"):
            baseline, target = exact[arm][split], exact["full"][split]
            check(set(baseline) == set(target), "Unmatched actor support")
            paired[split] = [target[a] - baseline[a] for a in sorted(set(actors).intersection(target))]
            check(len(paired[split]) == detail[split]["actors"], "Actor recount")
            if paired[split]:
                exact_mean = float(sum(paired[split]) / len(paired[split]))
                check(abs(exact_mean - detail[split]["mean"]) < 1e-12, "Paired recount")
                detail[split]["mean"] = exact_mean
        differences = paired["grid"]
        if infer:
            detail["exact"] = exact_flip(differences)
        else:
            detail["descriptive"] = {
                "positive": sum(d > 0 for d in differences), "negative": sum(d < 0 for d in differences),
                "zero": sum(d == 0 for d in differences), "min": float(min(differences)),
                "median": float(sorted(differences)[2]), "max": float(max(differences)),
            }
        comparison[arm] = detail
    return {
        "arms": metrics, "full_minus_control": comparison, "missing_pairs": int((~present).sum()),
        "same_hard_pairs": int(same.sum()), "available_pairs": int(present.sum()),
        "best_descriptive": summary(peak, actors, True), "ties": int(masks["ties"].sum()),
    }


def signal(crema, rav):
    primary, transfer = (panel["full_minus_control"] for panel in (crema, rav))
    check(set(primary) == set(transfer) and len(primary) >= 14, "Incomplete paired control set")
    return all(
        primary[k]["exact"]["strictly_positive"] and transfer[k]["grid"]["mean"] > 0
        and all(panel[k]["same_hard"]["support"] > 0 and panel[k]["same_hard"]["mean"] > 0 for panel in (primary, transfer))
        for k in primary
    )


def score(custody, index, queries, key, bank, fitted, original, second, controls, guard):
    verify_predictions(custody, index, queries, key, bank, fitted, original, second, controls)
    guard()
    matrix, scalar = source_votes(custody)
    pairs = index["pairs"]
    actions = original["actions"]
    hard = original["blind"]["hard"]
    actors = np.array(custody["actors"])
    payoff, present = utilities(matrix, pairs)
    results = {k: scores(payoff, v) for k, v in actions.items()}
    exact = recount(pairs, actors, scalar, actions, payoff, results, hard, guard)
    report = {}
    for name, part in (("crema", slice(0, 540)), ("rav", slice(540, 690))):
        report[name] = panel_score(
            {k: v[part] for k, v in actions.items()}, {k: v[part] for k, v in results.items()},
            exact, pairs[part], actors[part], hard, payoff[part], present[part], name == "crema", guard,
        )
        for arm, item in original["blind"]["native"].items():
            report[name]["arms"][arm]["native_status"] = invalid_reasons(
                item, original["blind"]["present"], key["inverse"], part,
            )
    predicted = original["blind"]["inferred"]
    correct = predicted == key["instructions"]
    report["instruction"] = {
        "prompts": len(correct), "goals_correct": int(correct[:, 0].sum()),
        "costs_correct": int(correct[:, 1].sum()), "both_correct": int(correct.all(1).sum()),
    }
    report["intersection_signal"] = signal(report["crema"], report["rav"])
    report["gain_available"] = "gain" in actions
    report["promotion"] = False
    report["scalar_recount"] = sum(v.size for v in actions.values())
    return report
