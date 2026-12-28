import argparse
import json
from collections import Counter, defaultdict

from scripts import reasoning_verbs_job as job
from scripts import reasoning_verbs_wire as wire


def conditional(inputs, outputs):
    targets = {r["id"]: r for r in inputs if r["kind"] == "preference"}
    if not targets or len(targets) != sum(r["kind"] == "preference" for r in inputs):
        raise ValueError("Missing or repeated preferences")
    wanted = {(ident, arm) for ident in targets for arm in ("C", "mute")}
    records = [r for r in outputs if (r["id"], r["arm"]) in wanted]
    actions = {(r["id"], r["arm"]): r["verb"] for r in records}
    if (
        set(actions) != wanted
        or len(records) != len(wanted)
        or not set(actions.values()) <= set(wire.MOVES)
    ):
        raise ValueError("Incomplete action coverage")
    by_preference = defaultdict(list)
    differences = correct = 0
    for key, r in targets.items():
        verb = actions[key, "C"]
        differences += int(verb != actions[key, "mute"])
        correct += int(verb == r["expected"])
        by_preference[r["group"], r["history"]].append((r["cue"], r["expected"], verb))
    counts = Counter(unchanged=0, correct=0, inverted=0, blocked=0)
    for readings in by_preference.values():
        if (
            len(readings) != 2
            or {v[0] for v in readings} != {-1, 1}
            or {v[1] for v in readings} != {"answer", "offer"}
        ):
            raise ValueError("Invalid counterfactual")
        first, second = sorted(readings)
        if first[2] == second[2]:
            counts["unchanged" if first[2] in ("answer", "offer") else "blocked"] += 1
        elif {first[2], second[2]} == {"answer", "offer"}:
            counts["correct" if first[1] == first[2] else "inverted"] += 1
        else:
            raise ValueError("Cue affected a protected action")
    if correct != 2 * counts["correct"] + counts["unchanged"]:
        raise ValueError("Inconsistent pair counts")
    return {
        "histories": len(by_preference),
        "pairs": dict(counts),
        "correct_actions": correct,
        "mute_disagreements": differences,
    }


def same_pace(inputs, outputs):
    actions = {r["id"]: r["verb"] for r in outputs if r["arm"] == "C"}
    if len(actions) != sum(r["arm"] == "C" for r in outputs) or set(actions) != {
        r["id"] for r in inputs
    }:
        raise ValueError("Expected one reply per question")
    pairs = defaultdict(list)
    worlds = Counter()
    unchanged = correct = 0
    for r in inputs:
        if r["kind"] == "preference":
            pairs[r["group"], r["cue"]].append((r["history"], r["expected"], actions[r["id"]]))
    for (group, _), pair in pairs.items():
        if (
            len(pair) != 2
            or len({t[0] for t in pair}) != 2
            or {t[1] for t in pair} != {"answer", "offer"}
        ):
            raise ValueError("Expected opposite preferences for the same facts and speed")
        unchanged += int(pair[0][2] == pair[1][2])
        hit = all(wanted == actual for _, wanted, actual in pair)
        correct += int(hit)
        worlds[group] += int(hit)
    if not pairs or set(pairs) != {(k, s) for k in worlds for s in (-1, 1)}:
        raise ValueError("Missing pace condition")
    return {
        "worlds": len(worlds),
        "fixed_cue_pairs": len(pairs),
        "unchanged": unchanged,
        "both_correct": correct,
        "all_four_correct": sum(v == 2 for v in worlds.values()),
    }


def diagnose(pin, decision_pin):
    root = job.home(pin)
    decision = job.bound(root / "grade_record.json", decision_pin)
    if decision["eligible"] or decision["mechanical"]:
        raise ValueError("Expected a development failure")
    folder, packet, result, passed = job.locked(pin, decision["prediction_pin"])
    if passed or set(result["counts"]) != {"dev"}:
        raise ValueError("Expected a development-only attempt")
    _, rows = job.unpack(folder, packet, result, "dev")
    details = conditional(packet["splits"]["dev"], rows)
    development = result["development"]
    if (
        details["histories"] != 16
        or details["correct_actions"] != development["counts"]["conditional_action_min_of_32"]
    ):
        raise ValueError("Development aggregate changed")
    return {
        "study": pin,
        "decision": decision,
        "decision_pin": decision_pin,
        "development": development,
        "conditional": details,
        "constant_pace": same_pace(packet["splits"]["dev"], rows),
        "held_generated": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pin", required=True)
    parser.add_argument("--decision-pin", required=True)
    args = parser.parse_args()
    print(json.dumps(diagnose(args.pin, args.decision_pin), sort_keys=True, indent=2))
