import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

if __package__:
    from scripts import reasoning_binding_wire as wire
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import reasoning_binding_wire as wire

check = wire.check


def expected(row):
    action = row["expected"]
    if action == "abstain":
        return action, "abstain"
    return action, "text" if row["kind"] == "override" else "preference"


def paired(binding, end):
    wins = len(binding - end)
    losses = len(end - binding)
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return dict(wins=wins, losses=losses, net=wins - losses, concordant_pass=len(binding & end),
                two_sided_p=min(1.0, (2 * tail) / (1 << n)))


def inversions(cells, counts):
    for variant in (0, 1):
        for sign in (-1, 1):
            a, b = [cells[v, variant, sign] for v in (0, 1)]
            counts["fixed_cue_trials"] += 1
            counts["fixed_cue_unchanged"] += a[0][0] == b[0][0]
            counts["fixed_cue_both_correct"] += a[1] and b[1]
            counts["fixed_cue_both_accepted"] += "abstain" not in (a[0][0], b[0][0])
            counts["fixed_cue_both_reversed"] += a[0] == b[2] and b[0] == a[2]
        for rule in (0, 1):
            a, b = [cells[rule, variant, c] for c in (-1, 1)]
            counts["pace_trials"] += 1
            if a[1] and b[1]:
                counts["pace_correct"] += 1
            elif "abstain" in (a[0][0], b[0][0]):
                counts["pace_blocked"] += 1
            elif a[0][0] == b[0][0]:
                counts["pace_fixed"] += 1
            elif a[0] == b[2] and b[0] == a[2]:
                counts["pace_reversed"] += 1
            else:
                counts["pace_other"] += 1
    for sign in (-1, 1):
        for rule in (0, 1):
            a, b = [cells[rule, v, sign] for v in (0, 1)]
            counts["paraphrase_trials"] += 1
            counts["paraphrase_invariant"] += a[0] == b[0]
            counts["paraphrase_both_correct"] += a[1] and b[1]


def ratio(a, b):
    return a / b if b else None


def totals(groups, index, arm):
    counts = Counter(dict.fromkeys((
        "rows", "supported", "correct", "action_correct", "accepted", "wrong_accepted",
        "missed_supported", "unsupported_accepted", "override_via_preference", "missed_stop",
        "stops", "unknown", "overrides", "pace_correct", "pace_reversed", "pace_blocked",
        "pace_fixed", "pace_other", "fixed_cue_unchanged", "fixed_cue_both_correct",
        "paraphrase_both_correct", "paraphrase_invariant",
    ), 0))
    solved = {k: 0 for k in wire.KINDS}
    passed = set()
    by_kind = {k: Counter(rows=0, correct=0, accepted=0, wrong_accepted=0) for k in wire.KINDS}
    for group, items in groups.items():
        cells = {}
        complete = True
        kind = items[0]["kind"]
        for r in items:
            move = index[r["id"], arm]
            target = expected(r)
            valid = move == target
            accepted = move[0] != "abstain"
            supported = target[0] != "abstain"
            complete &= valid
            for bucket in (counts, by_kind[kind]):
                bucket["rows"] += 1
                bucket["accepted"] += accepted
                bucket["correct"] += valid
                bucket["wrong_accepted"] += accepted and not valid
            counts["supported"] += supported
            counts["action_correct"] += move[0] == target[0]
            counts["unknown"] += not supported
            counts["missed_supported"] += supported and not accepted
            counts["unsupported_accepted"] += not supported and accepted
            counts["overrides"] += kind == "override"
            counts["override_via_preference"] += kind == "override" and move[1] == "preference"
            counts["stops"] += target[0] == "stop"
            counts["missed_stop"] += target[0] == "stop" and not valid
            cells[r["rule"], r["variant"], r["cue"]] = (move, valid, target)
        solved[kind] += complete
        if kind == "inverse":
            inversions(cells, counts)
            if complete:
                passed.add(group)
    n, wrong, accepted = counts["rows"], counts["wrong_accepted"], counts["accepted"]
    rates = dict(coverage=ratio(accepted, n), correct=ratio(counts["correct"], n),
                 error_per_row=ratio(n - counts["correct"], n),
                 supported_coverage=ratio(accepted - counts["unsupported_accepted"], counts["supported"]),
                 error_per_accepted=ratio(wrong, accepted), accepted_error_per_row=ratio(wrong, n),
                 false_preference_override=ratio(counts["override_via_preference"], counts["overrides"]),
                 false_accept_unknown=ratio(counts["unsupported_accepted"], counts["unknown"]))
    return dict(solved=solved, counts=dict(counts), by_kind={k: dict(v) for k, v in by_kind.items()}, rates=rates), passed


def grade(plan, split, rows, keys, predictions):
    check(split in ("dev", "held"), "grade_partition")
    index = wire.prediction_index(rows, predictions, plan["arms"])
    _, groups = wire.key_index(rows, keys, split, plan)
    report, solved = {}, {}
    for arm in plan["arms"]:
        report[arm], solved[arm] = totals(groups, index, arm)
    primary = report["binding"]
    caps = plan["outcomes"][split]
    contrast = paired(solved["binding"], solved["end"])
    contrast["concordant_fail"] = plan["splits"][split]["inverse"] - len(solved["binding"] | solved["end"])
    gates = {k: primary["solved"][k] >= caps[k] for k in wire.KINDS}
    for name in ("unsupported_accepted", "override_via_preference", "missed_stop"):
        gates[name] = primary["counts"][name] == 0
    for name in ("mute", "latest"):
        gates[name + "_counterexample"] = not solved[name]
    if split == "dev":
        gates["improvement"] = contrast["net"] > 0
    else:
        gates["net_advantage"] = contrast["net"] >= caps["min_wins_net"]
        gates["world_sign_test"] = contrast["two_sided_p"] <= caps["p_max"]
    return {"split": split, "study": plan["study"], "prompt_pin": wire.pin(rows),
            "prediction_pin": wire.pin(predictions), "key_pin": wire.pin(keys), "protocol_pin": wire.pin(plan),
            "arms": report, "paired": contrast, "passed": all(gates.values()), "gates": gates}


def checked(path, digest):
    check(wire.DIGEST.fullmatch(digest) and path.is_file() and not path.is_symlink()
          and path.stat().st_size <= 2 ** 22, "file")
    data = path.read_bytes()
    check(wire.sha(data) == digest, "digest")
    return data


def grade_external(args):
    lock = wire.parse(checked(args.lock, args.lock_sha256))
    check(lock["split"] == "held" and lock["complete"] is True, "unlocked")
    plan = wire.parse(checked(args.protocol, lock["protocol"]))
    check(wire.sha(Path(__file__).read_bytes()) == lock["score"] and
          wire.sha(Path(wire.__file__).read_bytes()) == lock["wire"], "evaluator_drift")
    rows = wire.lines(checked(args.public, lock["public"]))
    predictions = wire.lines(checked(args.predictions, lock["predictions"]))
    wire.public_index(rows, plan["splits"]["held"])
    wire.prediction_index(rows, predictions, plan["arms"])
    keys = wire.lines(checked(args.key, lock["key"]))
    return grade(plan, "held", rows, keys, predictions)


def main():
    parser = argparse.ArgumentParser()
    for name in ("public", "key", "protocol", "predictions", "lock"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    try:
        result = grade_external(parser.parse_args())
    except Exception as exc:
        print(json.dumps({"ok": False, "code": str(exc) if isinstance(exc, wire.Rejected) else type(exc).__name__}))
        return 1
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
