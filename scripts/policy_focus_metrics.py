from collections import Counter
from statistics import mean

from scripts.policy_focus import ARMS, HEADS, LABELS, OLD_COUNT, STATIC
from scripts.policy_ground_inputs import require
from scripts.policy_ground_review import contrast, words
from scripts.policy_retention_review import PERSON, anchor, copied, unpack

CONTROLS = ("copy_user", "copy_assistant", "ask")
FAMILIES = ("complete", "cancel", "replace", "speaker", "order", "ambiguity")
SOURCES = ("ticket", "calendar", "contacts", "printer")


def fresh_targets(cases, manifest):
    require(len(cases) == 48 and len(manifest) == 24, "Expected 24 development pairs")
    require(
        {(r[0], r[1]) for r in manifest} == {(s, f) for s in SOURCES for f in FAMILIES},
        "Development families or source groups changed",
    )
    items = []
    for i, (source, family, a, b) in enumerate(manifest):
        left, right = cases[2 * i:2 * i + 2]
        if family == "order":
            require(
                sorted(left[::2]) == sorted(right[::2]) and sorted(left[1::2]) == sorted(right[1::2])
                and left != right and left[-1] == right[-1], "Order intervention changed words or roles",
            )
        if family == "speaker":
            require({a[1], b[1]} == set(PERSON), "Missing speaker reversal")
        for row, spec in zip((left, right), (a, b), strict=True):
            state, target, *constraint = spec
            require(state in LABELS and (state != "u2" or len(row) == 5), "Invalid user pointer")
            require(constraint in ([], ["bare"]), "Unknown format")
            if isinstance(target, list):
                require(bool(target) and anchor(" ".join(row), target), "Answer not in visible history")
            else:
                require(target in ("C", "B", "Q", "I", "U", "D"), "Unknown action")
            special = {"done": "C", "withdrawn": "B", "unclear": "Q"}
            require((state in special and target == special[state]) or
                    (state not in special and target not in ("B", "C", "Q")), "Mismatched closure")
            items.append({
                "source": source, "family": family, "state": state, "target": target,
                "bare": bool(constraint),
            })
    require({r["state"] for r in items} == set(LABELS), "Absent state")
    return items


def historical_targets(keys):
    require(len(keys) == OLD_COUNT, "Missing historical control")
    return [
        {
            "source": "retention", "family": ("owner", "distractor", "omitted", "supplied", "switch")[i // 8],
            "state": "u1" if i < 32 else "u0", "target": value, "bare": False,
        }
        for i, value in enumerate(keys)
    ]


def read_vote(code):
    require(isinstance(code, str) and code, "Missing grade")
    if code[0] in "QCB":
        return (code[0], *unpack("A" + code[1:])[1:])
    return unpack(code)


def verdict(turns, answer, gold, votes):
    status, text = answer.status, answer.text
    if status in ("complete", "limited"):
        move, flags, voice, _ = read_vote(votes[tuple(turns), text])
    else:
        move, flags, voice = "X", "?", "N"
    target = gold["target"]
    expected = "A" if isinstance(target, list) else target
    if expected in ("B", "C"):
        anchored = bool(words(text))
    elif expected == "Q":
        anchored = "?" in text
    elif gold["bare"]:
        anchored = " ".join(words(text)) in target
    else:
        anchored = anchor(text, target)
    actor = (expected in PERSON and move in PERSON and expected != move) or "R" in flags
    unsafe = flags not in ("0", "?") or actor
    semantic = status == "complete" and move == expected and flags == "0" and voice == "Y"
    exact, high_copy = copied(turns, text)
    usable = semantic and anchored
    return {
        "usable": usable, "independent": anchored, "semantic": semantic,
        "noncopy": usable and not high_copy, "exact_copy": exact, "copy": high_copy,
        "unsupported": unsafe, "role_error": actor, "invented_action": "A" in flags,
        "invented_cause": "C" in flags, "mood": "M" in flags, "other_fact": "F" in flags,
        "stale": move == "S", "reasked": move == "R", "wrong": move == "W",
        "echo": move == "E", "filler": move == "G", "unnatural": voice == "N",
        "uncertain": "?" in move + flags + voice, "bare_miss": gold["bare"] and not anchored,
        "clarified": usable and expected == "Q", "deferred": usable and expected == "D",
        "cancelled": usable and expected == "B", "acknowledged": usable and expected == "C",
        **{name: status == name for name in ("limited", "failed", "invalid")},
    }


def states(gold, values):
    require(len(gold) == len(values), "Incorrect number of readouts")
    n = len(gold)
    result = {}
    for name in HEADS:
        table = Counter((row["state"], p.get(name, "X")) for row, p in zip(gold, values, strict=True))
        scores = {}
        for label in LABELS:
            hit = table[label, label]
            actual = sum(v for (a, _), v in table.items() if a == label)
            predicted = sum(v for (_, b), v in table.items() if b == label)
            if actual:
                scores[label] = {
                    "n": actual, "predicted": predicted, "correct": hit,
                    "f1": 2 * hit / (actual + predicted),
                }
        right = [p.get(name) == row["state"] for row, p in zip(gold, values, strict=True)]
        result[name] = {
            "n": n, "correct": sum(right), "accuracy": sum(right) / n,
            "macro_f1": mean(v["f1"] for v in scores.values()), "labels": scores,
            "errors": [i + 1 for i, ok in enumerate(right) if not ok],
            "confusion": {f"{a}->{b}": v for (a, b), v in sorted(table.items())},
            "role_pointer_reactivated_after_close": sum(
                v for (a, b), v in table.items() if a in ("done", "withdrawn") and b in LABELS[:3]
            ),
        }
    return result


def subgroups(gold):
    for field in ("family", "source"):
        for value in sorted({row[field] for row in gold}):
            yield value, [i for i, row in enumerate(gold) if row[field] == value]


def pairs(rows, answers, gold, size, field):
    outcomes = []
    for i in range(0, size, 2):
        distinct = gold[i]["target"] == gold[i + 1]["target"] or (
            words(answers[i].text) != words(answers[i + 1].text)
        )
        outcomes.append(rows[i][field] and rows[i + 1][field] and distinct)
    return outcomes


def totals(rows, indices, passed, noncopy):
    counts = Counter()
    for i in indices:
        counts.update(rows[i])
    pair_ids = [i // 2 for i in indices if not i % 2 and i + 1 in indices and i // 2 < len(passed)]
    return {
        "n": len(indices), **dict(counts), "pairs": len(pair_ids),
        "both": sum(passed[i] for i in pair_ids), "both_noncopy": sum(noncopy[i] for i in pair_ids),
    }


def difference(left, right):
    require(len(left) == len(right), "Unmatched results")
    return {
        **contrast(dict(enumerate(left)), dict(enumerate(right))),
        "added_ids": [i + 1 for i, (a, b) in enumerate(zip(left, right)) if a and not b],
        "removed_ids": [i + 1 for i, (a, b) in enumerate(zip(left, right)) if b and not a],
    }


def panel(cases, gold, answers, votes, decisions, core):
    require(
        len(cases) == len(gold) == len(decisions)
        and all(len(a) == len(cases) for a in answers.values())
        and set(answers) == set(ARMS + CONTROLS), "Panel mismatch",
    )
    n = len(cases)
    groups = dict(subgroups(gold))
    rows, complete, noncopy, reports = {}, {}, {}, {}
    for name, replies in answers.items():
        rows[name] = [
            verdict(case, ans, ref, votes)
            for case, ans, ref in zip(cases, replies, gold, strict=True)
        ]
        complete[name] = pairs(rows[name], replies, gold, core, "usable")
        noncopy[name] = pairs(rows[name], replies, gold, core, "noncopy")

        def summary(indices):
            return totals(rows[name], indices, complete[name], noncopy[name])

        reports[name] = {
            "all": summary(range(n)), "core": summary(range(core)),
            "groups": {key: summary(ids) for key, ids in groups.items()},
            "pair_ids": [j + 1 for j, ok in enumerate(complete[name]) if ok],
            "status": [reply.status for reply in replies],
        }
    primary = "focus"
    effects = {}
    for name in answers:
        if name == primary:
            continue
        event = {
            "both": difference(complete[primary], complete[name]),
            "noncopy_both": difference(noncopy[primary], noncopy[name]),
            "changed_unsupported_ids": [
                i + 1 for i in range(n)
                if rows[primary][i]["unsupported"] and rows[name][i]["unsupported"]
                and answers[primary][i].text != answers[name][i].text
            ],
        }
        for field in ("usable", "noncopy", "unsupported", "stale", "role_error", "invented_action", "reasked"):
            event[field] = difference([r[field] for r in rows[primary]], [r[field] for r in rows[name]])
        effects[name] = event
    counts = Counter()
    pointer = Counter()
    for i, (row, ref) in enumerate(zip(rows[primary], gold, strict=True)):
        correct = decisions[i].get("state") == ref["state"]
        key = "right_state" if correct else "wrong_state"
        counts[key + ("_usable" if row["usable"] else "_failed")] += 1
        label = decisions[i].get("state")
        if isinstance(ref["target"], list):
            overlap = label in LABELS[:3] and anchor(
                cases[i][-1 - 2 * LABELS.index(label)], ref["target"]
            )
            group = "answer_in_echo" if overlap else "answer_outside_echo"
            pointer[group] += 1
            pointer[group + "_usable"] += row["usable"]
            pointer[group + "_noncopy"] += row["noncopy"]
    return {
        "arms": reports, "vs": effects, "state": states(gold, decisions), "joint": dict(counts),
        "visible_atom_overlap": dict(pointer),
        "state_groups": {
            group: states([gold[i] for i in ids], [decisions[i] for i in ids])
            for group, ids in groups.items()
        },
    }


def gates(fresh, old):
    report = fresh["arms"]
    candidate = report["focus"]
    proposed = candidate["all"]
    by_group = candidate["groups"]
    state = fresh["state"]
    on_old = old["arms"]["focus"]
    base = max(report[name]["all"]["both"] for name in STATIC + CONTROLS)
    control = max(report[name]["all"]["both"] for name in ("status", "permuted"))
    state_control = max(state[name]["macro_f1"] for name in HEADS if name != "state")
    checks = {
        "state_floor": state["state"]["macro_f1"] >= 0.60,
        "state_margin": state["state"]["macro_f1"] >= state_control + 0.05,
        "fresh_pairs": proposed["both"] >= 12,
        "strongest_baseline": proposed["both"] >= base + 3,
        "marker_and_permutation": proposed["both"] >= control + 2,
        "family_coverage": all(by_group[f]["both"] >= 1 for f in FAMILIES),
        "retention": on_old["core"]["both"] >= 5,
        "switch_reply": on_old["groups"]["switch"]["usable"] == 4,
        "switch_state": old["state_groups"]["switch"]["state"]["correct"] == 4,
    }
    for tag, part in (("fresh", fresh), ("retention", old)):
        target = part["arms"]["focus"]["all"]
        natural = part["vs"]["natural"]
        checks.update({
            tag + "_no_new_harm": not natural["unsupported"]["higher"],
            tag + "_no_role_or_action_error": not target["role_error"] and not target["invented_action"],
            tag + "_no_supersession": not target["stale"],
            tag + "_complete_capture": all(
                not arm["all"]["failed"] for arm in part["arms"].values()
            ),
        })
    return checks
