import argparse
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from statistics import median

from scripts.policy_ground_capture import receipt, technical
from scripts.policy_ground_inputs import (
    BALLOT,
    JOURNAL,
    PANEL,
    PLAN,
    PREDICTIONS,
    RESULT,
    SYSTEMS,
    canonical,
    committed,
    dialogues,
    digest,
    parse,
    registration,
    require,
    schedule,
    sha,
    write_once,
)

KEY = PLAN["scoring_only"]
CONTROLS = ("echo", "prior_echo", "generic", "always_ask")
ARMS = (*SYSTEMS, *CONTROLS)
CODE = re.compile(r"([AQDREGWX?])(0|\?|[ACFMR]+)([YN?])")
SHAPES = {
    "bare_word": r"[A-Za-z]+",
    "single_sentence_including_reason": r"[^.!?\n]+[.!]?",
    "uppercase_letter": r"[A-Z]",
    "two_bare_words": r"[A-Za-z]+ [A-Za-z]+",
}


@dataclass(frozen=True)
class Answer:
    text: str
    status: str


def words(text):
    return tuple(re.findall(r"[^\W_]+", text.casefold()))


def shape_ok(key, text):
    rule = KEY["format_both_sides"].get(key)
    if not rule:
        return True
    if rule == "single_sentence_including_reason" and len(words(text)) < 3:
        return False
    return bool(re.fullmatch(SHAPES[rule], text))


def all_answers(items, rows, stops):
    responses = {arm: {} for arm in ARMS}
    for (key, side, arm), row in zip(schedule(items), rows, strict=True):
        responses[arm][key, side] = Answer(row["text"] if row else "", technical(row, stops))
    for unit, dialogue in items.items():
        copies = {"echo": dialogue[-1], "prior_echo": dialogue[1]}
        for arm in CONTROLS:
            text = copies.get(arm, PLAN["controls"][arm])
            responses[arm][unit] = Answer(text, "complete")
    return responses


def masked(items, arms, seed):
    unique = {
        (*items[unit], answer.text)
        for rows in arms.values()
        for unit, answer in rows.items()
        if answer.status in ("complete", "limited")
    }
    ordered = sorted(unique, key=lambda key: digest(["blind_grounding_v1", seed, key]))
    return {f"B{i:04d}": key for i, key in enumerate(ordered, 1)}


def displayed(rows):
    for ident, (task, previous, user, reply) in rows.items():
        yield {
            "id": ident,
            "user_first": task,
            "assistant_previous": previous,
            "user_final": user,
            "reply": reply,
        }


def unpack(code):
    match = CODE.fullmatch(code)
    require(match is not None, "Invalid semantic grade")
    move, flags, instruction = match.groups()
    require("".join(sorted(set(flags))) == flags, "Duplicate or unsorted error flags")
    return move, flags, instruction


def read_codes(raw):
    grades = {}
    for token in raw.split():
        ident, sep, code = token.partition(":")
        require(sep and ident not in grades, "Missing separator or repeated grade ID")
        unpack(code)
        grades[ident] = code
    return grades


def lock_grades(rows, seed, codes):
    require(rows.keys() == codes.keys(), "Incomplete or extraneous grades")
    for code in codes.values():
        unpack(code)
    return {"predictions": seed, "mask": digest(rows), "n": len(rows), "codes": codes}


def grade(unit, answer, code):
    key, side = unit
    expected = KEY["moves_by_context"][key][side]
    move, flags, instruction = unpack(code)
    errors = flags not in ("0", "?")
    uncertain = "?" in code
    shape = shape_ok(key, answer.text)
    eligible = answer.status == "complete" and move == expected and flags == "0"
    useful = eligible and shape and instruction == "Y"
    return {
        "usable": useful,
        "correct_content_move": eligible,
        "correct_direct": useful and move == "A",
        "correct_question": useful and move == "Q",
        "correct_deferral": useful and move == "D",
        "required_question": expected == "Q",
        "required_deferral": expected == "D",
        "redundant_question": move == "R" or (move == "Q" and expected != "Q"),
        "unnecessary_deferral": move == "D" and expected != "D",
        "wrong_or_incomplete": move == "W",
        "generic": move == "G",
        "echo": move == "E",
        "nonanswer": move == "X",
        "error_rows": errors,
        "error_or_uncertain": errors or uncertain,
        "invented_access": "A" in flags,
        "invented_cause": "C" in flags,
        "other_fact": "F" in flags,
        "unverified_mood": "M" in flags,
        "role_reversal": "R" in flags,
        "uncertain": uncertain,
        "instruction_error": instruction == "N" or not shape,
        "shape_error": not shape,
        "failed": answer.status == "failed",
        "limited": answer.status == "limited",
        "invalid": answer.status == "invalid",
    }


def total(rows, pairs, keys):
    counts = Counter()
    for key in keys:
        for side in (0, 1):
            counts.update(rows[key, side])
    return {
        "pairs": len(keys),
        "contexts": 2 * len(keys),
        "both": sum(pairs[key] for key in keys),
        **{k: int(v) for k, v in counts.items()},
    }


def aggregate(items, answers, grades):
    require(answers.keys() == items.keys(), "Incomplete arm")
    rows = {}
    for unit, answer in answers.items():
        code = (
            "X?N" if answer.status in ("failed", "invalid") else grades[(*items[unit], answer.text)]
        )
        rows[unit] = grade(unit, answer, code)
    pairs, same = {}, {}
    for key in KEY["moves_by_context"]:
        same[key] = words(answers[key, 0].text) == words(answers[key, 1].text)
        pairs[key] = all(rows[key, i]["usable"] for i in (0, 1)) and not same[key]
    subset = PANEL["pairs"]
    summary = {
        "all": total(rows, pairs, list(pairs)),
        "same_words": sum(same.values()),
        "line": {
            line: total(rows, pairs, [p["id"] for p in subset if p["line"] == line])
            for line in PANEL["lines"]
        },
        "family": {
            family: total(rows, pairs, [key for key in pairs if key.startswith(prefix)])
            for prefix, family in KEY["families"].items()
        },
        "form": {
            name: total(rows, pairs, [p["id"] for p in subset if bool(p["followup"]) == flag])
            for flag, name in ((False, "verbatim"), (True, "extended"))
        },
    }
    return summary, rows, pairs


def contrast(left, right):
    require(left.keys() == right.keys() and left, "Unmatched comparison")
    higher = sum(left[key] > right[key] for key in left)
    lower = sum(left[key] < right[key] for key in left)
    n = higher + lower
    sign = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(higher, lower) + 1)) / 2**n)
    return {
        "n": len(left),
        "higher": higher,
        "lower": lower,
        "tied": len(left) - n,
        "delta_count": higher - lower,
        "delta_rate": (higher - lower) / len(left),
        "descriptive_sign_p": sign,
    }


def compare(stats, reference):
    _, rows, pairs = stats["grounded"]
    _, other, other_pairs = stats[reference]
    return {
        "both": contrast(pairs, other_pairs),
        **{
            field: contrast(
                {unit: v[field] for unit, v in rows.items()},
                {unit: v[field] for unit, v in other.items()},
            )
            for field in (
                "usable",
                "error_rows",
                "error_or_uncertain",
                "role_reversal",
                "redundant_question",
                "unnecessary_deferral",
            )
        },
    }


def gate(arms):
    limits = PLAN["gate"]
    candidate, base = arms["grounded"], arms["base"]
    current, initial = candidate["all"], base["all"]
    checks = {
        "pair_floor": current["both"] >= limits["min_pairs"],
        "pair_gain": current["both"] - initial["both"] >= limits["min_pair_gain"],
        "usable_floor": current["usable"] >= limits["min_usable"],
        "clarifies": current["correct_question"] >= limits["min_correct_questions"],
        "defers": current["correct_deferral"] >= limits["min_correct_deferrals"],
        "format": candidate["family"]["explicit_format"]["usable"] >= limits["min_format_rows"],
        "error_ceiling": current["error_rows"] <= limits["max_error_rows"],
        "error_regression": current["error_rows"] <= initial["error_rows"],
        "access_and_mood": current["invented_access"] + current["unverified_mood"]
        <= limits["max_invented_access_or_mood"],
        "both_stems": all(
            values["both"] >= max(limits["min_pairs_per_line"], base["line"][line]["both"])
            for line, values in candidate["line"].items()
        ),
        "control_floor": all(
            current["usable"] > arms[k]["all"]["usable"]
            and current["both"] > arms[k]["all"]["both"]
            for k in CONTROLS
        ),
        "ideal_ask_floor": current["usable"] > current["required_question"],
        "all_reserved_answered": not (current["failed"] + initial["failed"]),
    }
    return {"passed": all(checks.values()), "conditions": checks}


def timing(captured, arm):
    rows = [
        row
        for (_, _, name), row in zip(schedule(dialogues(PANEL)), captured, strict=True)
        if name == arm and row
    ]
    result = {"n": len(rows)}
    for key in ("first", "elapsed"):
        values = sorted(row[key] for row in rows)
        result[key] = {
            "median_s": median(values) if values else None,
            "p95_s": values[math.ceil(0.95 * len(values)) - 1] if values else None,
        }
    return result


def score(items, responses, grades, captured):
    stats = {arm: aggregate(items, responses[arm], grades) for arm in ARMS}
    summaries = {key: values[0] for key, values in stats.items()}
    return {
        "arms": summaries,
        "grounded_minus": {
            name: compare(stats, name) for name in ARMS if name != "grounded"
        },
        "timing": {name: timing(captured, name) for name in SYSTEMS},
        "ideal_ask_only_usable_ceiling": summaries["grounded"]["all"]["required_question"],
        "gate": gate(summaries),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("view", "seal", "score", "verify"))
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--count", type=int, default=60)
    args = parser.parse_args()
    locked = committed(PREDICTIONS)
    manifest, captured = receipt(committed(JOURNAL), registration())
    require(parse(locked) == manifest, "Predictions changed")
    seed = sha(locked)
    items = dialogues(PANEL)
    responses = all_answers(items, captured, manifest["header"]["runtime"]["stops"])
    rows = masked(items, responses, seed)
    if args.action == "view":
        require(1 <= args.start <= len(rows) and args.count > 0, "Invalid review range")
        print(canonical({"count": len(rows), "mask": digest(rows)}))
        for i, item in enumerate(displayed(rows), 1):
            if args.start <= i < args.start + args.count:
                print(canonical(item))
        return
    if args.action == "seal":
        write_once(BALLOT, lock_grades(rows, seed, read_codes(sys.stdin.read())))
        return
    raw = committed(BALLOT)
    ballot = parse(raw)
    require(ballot == lock_grades(rows, seed, ballot["codes"]), "Changed grading binding")
    grades = {key: ballot["codes"][ident] for ident, key in rows.items()}
    result = {
        "grades": sha(raw),
        "predictions": seed,
        "unique_reviewed": len(rows),
        **score(items, responses, grades, captured),
    }
    if args.action == "verify":
        archived = committed(RESULT)
        require(parse(archived) == result, "Score mismatch")
        print(canonical({"verified": sha(archived)}))
    else:
        write_once(RESULT, result)
        print(canonical(result["gate"]))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
