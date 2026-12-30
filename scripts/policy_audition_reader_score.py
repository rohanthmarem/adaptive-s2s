import csv
import json
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np

from inkling_duplex.reasoning_audition import GOAL_COLUMNS, ORDINARY
from scripts import policy_audition_reader_predict as prediction
from scripts import reasoning_audition_score as audit
from scripts.policy_audition_reader_design import (
    DECISIONS, FAMILIES, PROMPTS, TRAIN_LINES, audit_grid, panel,
)
from scripts.policy_audition_reader_fit import with_other
from scripts.reasoning_audition_design import FOIL, crema_grid
from scripts.reasoning_audition_predict import structured
from scripts.reasoning_gain_store import check, committed, digest


def selected_voice(stream, names):
    fields = next(csv.reader([next(stream)]))
    file_col, code_col = fields.index("fileName"), fields.index("")
    width = max(file_col, code_col) + 1
    selected = {name.removeprefix("cremad_") for name in names}
    for line in stream:
        prefix = line.rstrip("\r\n").split(",", width)
        if len(prefix) < width or prefix[file_col].strip('"') not in selected:
            continue
        if int(prefix[code_col].strip('"')) // 100000 != 1:
            continue
        row = dict(zip(fields, next(csv.reader([line])), strict=True))
        check(row["fileName"] in selected and int(row[""]) // 100000 == 1, "Voice vote selector")
        yield row


def official_votes(custody):
    from scripts import v6_perceived_strength_data as data
    from scripts import v6_rav_ratings_data as rav

    held = custody["names"]
    training = custody["train_names"]
    train_actors = {n.rsplit("_", 3)[0] for n in training}
    allowed = {name for row in crema_grid(train_actors, TRAIN_LINES) for name in row[2:]}
    crema = [n for n in held if n.startswith("cremad_")]
    official = data.official_names(audit.RAV)
    check(
        len(set(training)) == len(training) == 1409 and len(train_actors) == 59
        and len(allowed - set(training)) == 7 and set(training) <= allowed
        and not train_actors.intersection(custody["actors"])
        and len(crema) == 216 and len(held) == 516 and set(held) - set(crema) == set(official),
        "Actor, script or source leakage",
    )
    with data.verified(data.CSV).open(newline="") as stream:
        names = training + crema
        first = audit.crema_votes(selected_voice(stream, names), names)
    check(
        np.allclose(np.stack([first[n][0] for n in training]), custody["train_mass"], rtol=0, atol=1e-7),
        "Corrected training source mismatch",
    )
    mapping = json.loads(committed(rav.LOCK))
    check(
        rav.digest(rav.PLAN) == mapping["plan"] and rav.digest(Path(rav.__file__)) == mapping["source"],
        "Rating scheme changed",
    )
    rows = rav.unique(rav.speech(data.verified(data.BOOK), rav.CODES["validity_sheet"], set(official)))
    second = audit.rav_votes(rows, official, mapping["scheme"]["validity"], rav.CODES["none"], rav.encode)
    votes = first | second
    matrix = np.stack([votes[n][0][list(GOAL_COLUMNS)] for n in held])
    scalar = [votes[n][1] for n in held]
    check(np.array_equal(matrix, np.asarray(scalar, np.float64)), "Official scalar disagreement")
    return matrix, scalar


def instructions(q, key, line_ids):
    indices = key["table"][line_ids]
    truth = key["instructions"][indices]
    labels = truth[..., 0] * 2 + truth[..., 1]
    foil = np.asarray(FOIL)[truth[..., 0]]
    result = {}
    for arm, posterior in q.items():
        mass = posterior[indices]
        grid = mass.reshape(*labels.shape, 4, 2)
        goal, cost = grid.sum(-1).argmax(-1), grid.sum(-2).argmax(-1)
        correct = (goal == truth[..., 0]) & (cost == truth[..., 1])
        joint = mass.argmax(-1) == labels
        result[arm] = {
            "total": labels.size, "goal": int((goal == truth[..., 0]).sum()),
            "cost": int((cost == truth[..., 1]).sum()), "joint": int(joint.sum()),
            "both_marginals": int(correct.sum()), "rejected_goal": int((goal == foil).sum()),
            "rejected_cost": int((cost != truth[..., 1]).sum()),
            "joint_brier": float(np.square(mass - np.eye(8)[labels]).sum(-1).mean()),
            "per_family_joint": joint.sum((0, 2, 3)).tolist(),
        }
    return result


def canonical(values, key):
    check(values.shape == (DECISIONS,), "Missing blind rows")
    return values[key["inverse"]].reshape(FAMILIES, 690, 4, 2, 2)


def counterfactuals(grid):
    check(grid.shape[2:] == (4, 2, 2), "Expected family, pair, goal, amount, order")
    return {
        "take_swap": grid[..., ::-1],
        "cost_swap": grid[:, :, :, ::-1, :],
        "goal_swap": grid[:, :, FOIL, :, :],
    }


def actions(blind, queries, key, payoff):
    choices = {k: canonical(v["actions"], key) for k, v in blind["native"].items()}
    choices.update({k: canonical(v, key) for k, v in blind["analytic"].items()})
    choices["always_retake"] = np.full_like(choices["direct"], 2)
    for name, audio in (("raw", "raw"), ("calibrated", "direct")):
        labels = structured(blind["audio"][audio][:, :4], queries["rows"], key["instructions"])
        choices["oracle_instruction_" + name] = canonical(labels, key)
    choices["oracle_vote_bound"] = np.broadcast_to(payoff.argmax(-1).astype(np.int8), choices["direct"].shape)
    for name in ("native_fixed", "native_learned", "direct"):
        choices.update({name + "_" + k: v for k, v in counterfactuals(choices[name]).items()})
    return choices


def exact_actor_totals(action, scores, pairs, actors, scalar, same, guard):
    first = ((action[..., 0] == 0).sum((0, 3)) + (action[..., 1] == 1).sum((0, 3)))
    second = ((action[..., 0] == 1).sum((0, 3)) + (action[..., 1] == 0).sum((0, 3)))
    repeats = (action == 2).sum((0, 2, 4))
    invalid = (action < 0).sum((0, 2, 3, 4))
    quota = action.shape[0] * 16
    check(
        ((first + second).sum(1) + repeats.sum(1) + invalid == quota).all(),
        "Invalid, earlier, current or retake lost",
    )
    totals = []
    for i, (a, b) in enumerate(pairs):
        if not i % 64:
            guard()
        value = Fraction(int(repeats[i, 0] + 3 * repeats[i, 1]), 5) - int(invalid[i])
        for g in range(4):
            value += int(first[i, g]) * scalar[a][g] + int(second[i, g]) * scalar[b][g]
        totals.append(value / quota)
    check(np.allclose(np.asarray(totals, float), scores.mean((0, 2, 3, 4)), atol=1e-12, rtol=0), "Scalar recount")

    def group(mask):
        result = {}
        for actor in sorted(set(actors)):
            positions = np.flatnonzero((actors == actor) & mask)
            if len(positions):
                result[actor] = sum(totals[i] for i in positions) / len(positions)
        return result

    return {"grid": group(True), "same_hard": group(same)}


def mean(values):
    return float(sum(values) / len(values)) if len(values) else None


def summarize(actions_, results, payoff, exact):
    eligibility = {}
    for label, by_goal in (("goal_switch", True), ("cost_switch", False)):
        counts = [audit.switched(payoff, row, by_goal) for row in actions_]
        eligibility[label] = {k: sum(c[k] for c in counts) for k in counts[0]}
        eligibility[label]["per_family_correct"] = [c["both_correct"] for c in counts]
    optimum = results == payoff.max(-1)
    families = results.mean((1, 2, 3, 4))
    order = actions_[..., 0]
    reverse = actions_[..., 1]
    correct_exchange = (order >= 0) & (reverse == np.array([1, 0, 2])[np.maximum(order, 0)])
    consistent = (actions_ == actions_[:1]).all(0) & (actions_[0] >= 0)
    payoff_mean = mean(list(exact["grid"].values()))
    check(abs(payoff_mean - results.mean()) < 1e-12, "Actor weighting mismatch")
    return eligibility | {
        "payoff": payoff_mean, "regret": float(payoff.max(-1).mean() - payoff_mean),
        "same_hard": mean(list(exact["same_hard"].values())), "same_hard_actors": len(exact["same_hard"]),
        "decisions": actions_.size, "actions": [int((actions_ == i).sum()) for i in range(3)],
        "invalid": int((actions_ == -1).sum()), "optimal": int(optimum.sum()),
        "both_orders_optimal": int(optimum.all(-1).sum()), "order_equivariant": int(correct_exchange.sum()),
        "ordered_pair_tasks": order.size, "same_task_all_wordings_agree_valid": int(consistent.sum()),
        "same_task_total": consistent.size, "family_payoff": families.tolist(),
        "family_min": float(families.min()), "family_max": float(families.max()),
    }


def invalid_counts(native, key, chosen):
    counts = {}
    for arm, entry in native.items():
        tied = ~entry["unique"]
        special = entry["raw"] >= ORDINARY
        invalid = entry["actions"] == -1
        counts[arm] = {
            name: int(canonical(mask, key)[:, chosen].sum())
            for name, mask in (
                ("tied_max", tied), ("special", ~tied & special), ("other_ordinary", ~tied & ~special & invalid),
            )
        }
        check(sum(counts[arm].values()) == int(canonical(invalid, key)[:, chosen].sum()), "Invalid accounting")
    return counts


def contrasts():
    yield "raw", "ridge_raw"
    yield "raw", "decomposed_raw"
    yield "direct", "raw"
    yield "direct", "direct_take_swap"
    yield "direct", "no_audio"
    yield "native_fixed", "native_raw"
    yield "native_fixed", "direct"
    yield "native_learned", "native_fixed"
    for name, silence in (("native_fixed", "native_no_audio"), ("native_learned", "learned_no_audio")):
        for other in ("always_retake", "frozen_full", silence, name + "_take_swap", name + "_goal_swap", name + "_cost_swap"):
            yield name, other


def compare(exact, detail, main, guard):
    result = {}
    for a, b in contrasts():
        guard()
        item = {}
        for subset in ("grid", "same_hard"):
            first, second = exact[a][subset], exact[b][subset]
            check(first.keys() == second.keys(), "Unpaired study comparison")
            diff = [first[k] - second[k] for k in sorted(first)]
            item[subset] = {
                "actors": len(diff), "delta": mean(diff), "wins": sum(v > 0 for v in diff),
                "losses": sum(v < 0 for v in diff), "ties": sum(v == 0 for v in diff),
            }
            if subset == "grid" and main:
                item["exact"] = audit.exact_flip(diff)
        item["family_delta"] = (np.array(detail[a]["family_payoff"]) - detail[b]["family_payoff"]).tolist()
        result[a + "_minus_" + b] = item
    return result


def split(chosen, votes, scalar, pairs, actors, payoff, choices, blind, key, guard, *, main):
    actor = np.asarray(actors)[chosen]
    selected = pairs[chosen]
    audience = payoff[chosen]
    check(
        selected.shape == (540 if main else 150, 2)
        and len(np.unique(actor)) == (18 if main else 5) and (np.unique(actor, return_counts=True)[1] == 30).all(),
        "Panel quota",
    )
    same = np.diff(blind["audio"]["hard"][selected], axis=1).ravel() == 0
    clips = np.unique(selected)
    check(len(clips) == (216 if main else 300), "Clip denominator")
    target = with_other(votes[clips])
    brier = {
        arm: float(np.square(blind["audio"][arm][clips] - target).sum(1).mean())
        for arm in ("raw", "direct")
    }
    details, exact = {}, {}
    for name, grid in choices.items():
        guard()
        action = grid[:, chosen]
        values = audit.scores(np.broadcast_to(audience, (*action.shape, 3)), action)
        exact[name] = exact_actor_totals(action, values, selected, actor, scalar, same, guard)
        details[name] = summarize(action, values, audience, exact[name])
    comparisons = compare(exact, details, main, guard)
    return {
        "actors": len(set(actor)), "pairs": len(actor), "clips": len(clips), "same_hard_pairs": int(same.sum()),
        "unique_tasks": len(actor) * 16, "decisions_per_arm": len(actor) * 16 * FAMILIES,
        "vote_brier": brier, "arms": details, "comparisons": comparisons,
        "invalid_reasons": invalid_counts(blind["native"], key, chosen),
    }


def gates(analysis, language):
    metrics, arms = analysis["comparisons"], analysis["arms"]

    def positive(a, b):
        return metrics[a + "_minus_" + b]["exact"]["strictly_positive"]

    reader = (
        language["joint"]["joint"] > language["ridge"]["joint"]
        and all(arms["raw"][s]["both_correct"] > arms["ridge_raw"][s]["both_correct"]
                for s in ("goal_switch", "cost_switch"))
        and positive("raw", "ridge_raw")
    )
    same = metrics["direct_minus_raw"]["same_hard"]["delta"]
    listener = (
        analysis["vote_brier"]["direct"] < analysis["vote_brier"]["raw"]
        and positive("direct", "raw") and same is not None and same > 0
        and positive("direct", "direct_take_swap")
    )
    flags = {}
    for name, silence in (("native_fixed", "native_no_audio"), ("native_learned", "learned_no_audio")):
        flags[name] = all(positive(name, other) for other in (
            "always_retake", "frozen_full", silence, name + "_take_swap", name + "_goal_swap", name + "_cost_swap",
        ))
    return flags | {
        "reader": reader, "listener": listener, "overall": reader and listener and flags["native_fixed"],
    }


def score(first, second, bank, bridge, old, queries, key, index, custody, language, frames, guard):
    prediction.replay(first, second)
    prediction.verify(first, bank, queries, bridge, old, guard)
    audit.validate_assignment(custody, index)
    audit_grid(queries, key, index["pairs"], index["line"])
    check(digest(panel(language, frames, index)) == digest((queries, key)), "Owner key regeneration")
    guard()
    matrix, scalar = official_votes(custody)
    pairs = index["pairs"]
    payoff, present = audit.utilities(matrix, pairs)
    check(present.all(), "Incomplete acoustic coverage")
    for i, (a, b) in enumerate(pairs):
        for g, c, order in product(range(4), range(2), range(2)):
            earlier, current = (b, a) if order else (a, b)
            options = scalar[earlier][g], scalar[current][g], Fraction(1 + 2 * c, 5)
            check(tuple(map(float, options)) == tuple(payoff[i, g, c, order]), "Vote or take-order mismatch")
    choices = actions(first, queries, key, payoff)
    instruction = {
        label: instructions(first["requests"], key, lines)
        for label, lines in (("all", slice(None)), ("crema", slice(0, 2)), ("rav", slice(2, 4)))
    }
    check(instruction["all"]["joint"]["total"] == PROMPTS, "Language denominator")
    results = {
        label: split(
            part, matrix, scalar, pairs, custody["actors"], payoff, choices, first, key, guard, main=main,
        )
        for label, part, main in (("crema", slice(0, 540), True), ("rav", slice(540, 690), False))
    }
    return results | {
        "instruction": instruction, "gates": gates(results["crema"], instruction["all"]),
        "deployed": False, "same_audio_as_p94b": True, "unseen_wording_families": FAMILIES,
        "exact_replay": True, "recounted_decisions_per_arm": DECISIONS,
    }
