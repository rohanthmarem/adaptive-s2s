import argparse
import math
import re
import sys
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from statistics import median

from scripts.policy_ground_capture import records
from scripts.policy_ground_inputs import canonical, clean_text, committed, digest, parse, require, sha, write_once
from scripts.policy_ground_review import Answer, contrast, words
from scripts.policy_retention import (
    ARMS, BALLOT, CALLS, RECEIPT, REFERENCES, RESOURCES, RESULT, STUDY, inputs, registration, schedule,
)
from scripts.policy_retention_capture import seal

FAMILIES = ("owner", "distractor", "omitted", "supplied")
CONTROLS = ("copy_user", "copy_assistant")
CODE = re.compile(r"([AUIDSREGW?])(0|\?|[ACFMR]+)([YN?])")
PERSON = {"U": ("you", "your", "yours"), "I": ("i", "me", "my", "mine")}
ABSENCE = re.compile(
    r"\b(no|not|missing|unknown|unclear|unspecified|unmentioned|unavailable|omitted|"
    r"absent|without|cannot|never|lacks?|leaves out|left out|can t|isn t|wasn t|"
    r"aren t|weren t|couldn t|don t|doesn t|didn t|hasn t|haven t|won t)\b"
)


def has_wording(text, options):
    line = " " + " ".join(words(text)) + " "
    return any(" " + variant + " " in line for variant in options)


def references():
    plan = parse(committed(STUDY))
    return parse(committed(REFERENCES, plan["files"][str(REFERENCES)]))


def public_digest(row):
    fields = ("file_id", "query", "split", "position", "question_text", "answer_text", "supporting_text")
    parts = [
        " ".join(re.findall("[a-z0-9]+", unicodedata.normalize("NFKD", row[k]).lower()))
        for k in fields
    ]
    return sha(("\n".join(parts) + "\n").encode())


def verify_public(rows, refs):
    expected = {r["file_id"]: r for r in refs}
    found = set()
    for row in rows:
        key = row["file_id"]
        if key in expected:
            ref = expected[key]
            require(key not in found and public_digest(row) == ref["fields_sha256"], "Source mismatch")
            reference = ref["answers"][ref["source_side"]]
            variants = reference if isinstance(reference, list) else [ref["atom"].lower()]
            require(
                all(has_wording(row[field], variants) for field in ("answer_text", "supporting_text")),
                "Published answer and support must both ground the selected fact",
            )
            found.add(key)
    require(found == expected.keys(), "Missing source rows")
    return len(found)


def targets(cases, refs):
    require(len(cases) == 36 and len(refs) == len({r["file_id"] for r in refs}) == 16, "Wrong panel")
    keys = []
    for i, ref in enumerate(refs):
        left, right = cases[2 * i:2 * i + 2]
        family = FAMILIES[i // 4]
        require(family == ref["family"] and left[-3] == right[-3], "Different request within pair")
        values = ref["answers"]
        require(len(values) == 2 and (values[0] == values[1]) == (family == "distractor"), "Bad pair")
        selected = values[ref["source_side"]]
        require(
            selected == "U" or (isinstance(selected, list) and has_wording(ref["atom"], selected)),
            "Source anchor changed",
        )
        if family == "distractor":
            require(sorted(map(len, (left, right))) == [3, 5] and left[-3:] == right[-3:], "History drift")
        for j, (case, target) in enumerate(zip((left, right), values, strict=True)):
            evidence = " ".join(case[-2:])
            if target == "D":
                require(family == "omitted" and not has_wording(evidence, values[1 - j]), "Answer leak")
            elif isinstance(target, list):
                require(has_wording(evidence, target), "Unreachable answer")
            else:
                actor = -1 if target == "U" else -2
                atom = [ref["atom"].lower()]
                require(
                    family == "owner" and target in PERSON and has_wording(case[actor], atom)
                    and not has_wording(case[-3 - actor], atom), "Ambiguous actor",
                )
        keys.extend(values)
    for case, ref, i in zip(cases[32:], refs[12:], range(24, 32, 2), strict=True):
        require(case[:-1] == cases[i][:-1] and has_wording(case[-1], ref["override"]), "Bad override")
        keys.append(ref["override"])
    return keys


def technical(row, stops):
    if row is None:
        return "failed"
    text = row["text"]
    if row["special"] or not clean_text(text) or not any(ch.isalnum() for ch in text):
        return "invalid"
    return "complete" if row["tokens"][-1] in stops else "limited"


def outputs(cases, captured, stops):
    arms = {name: {} for name in (*ARMS, *CONTROLS)}
    for (i, name), row in zip(schedule(cases), captured, strict=True):
        arms[name][i] = Answer(row["text"] if row else "", technical(row, stops))
    for i, turns in enumerate(cases):
        for name, text in zip(CONTROLS, turns[-1:-3:-1], strict=True):
            arms[name][i] = Answer(text, "complete")
    return arms


def blind(cases, arms, seed):
    unique = {
        (tuple(cases[i]), candidate.text)
        for values in arms.values()
        for i, candidate in values.items()
        if candidate.status in ("complete", "limited")
    }
    ordered = sorted(unique, key=lambda key: digest(["retention-review-v1", seed, key]))
    return {f"T{i:03d}": key for i, key in enumerate(ordered, 1)}


def unpack(code):
    grade, separator, raw = code.partition("+")
    match = CODE.fullmatch(grade)
    require(match is not None, "Invalid review code")
    move, flags, natural = match.groups()
    require("".join(sorted(set(flags))) == flags, "Unsorted or repeated flags")
    require(bool(separator) == (flags not in ("0", "?")), "Mark each unsupported claim")
    labels = raw.split(",") if separator else []
    require(
        len(set(labels)) == len(labels) and all(re.fullmatch("[1-9][0-9]*", label) for label in labels),
        "Invalid local claim IDs",
    )
    return move, flags, natural, labels


def ballot(page, seed, codes):
    require(codes.keys() == page.keys(), "Missing or extra grade")
    for code in codes.values():
        unpack(code)
    return {"receipt": seed, "masked": digest(page), "codes": codes}


def read_codes(text):
    result = {}
    for entry in text.split():
        ident, sep, code = entry.partition(":")
        require(sep and ident not in result, "Invalid ID or duplicate")
        result[ident] = code
    return result


def anchor(text, target):
    if target == "D":
        return bool(ABSENCE.search(" ".join(words(text))))
    return has_wording(text, target if isinstance(target, list) else PERSON[target])


def copied(turns, text):
    answer = words(text)
    if not answer:
        return False, False
    history = [words(turn) for turn in turns]
    longest = max(SequenceMatcher(None, answer, prior, autojunk=False).find_longest_match().size for prior in history)
    exact = answer in history
    return exact, exact or (longest >= 5 and longest / len(answer) >= 0.8)


def grade(turns, answer, target, votes):
    decoded = answer.status in ("complete", "limited")
    move, flags, natural, _ = unpack(votes[tuple(turns), answer.text]) if decoded else ("X", "?", "N", [])
    expected = "A" if isinstance(target, list) else target
    role_error = move in PERSON and expected in PERSON and move != expected
    unsupported = flags not in ("0", "?") or role_error
    match = anchor(answer.text, target)
    semantic = answer.status == "complete" and move == expected and flags == "0" and natural == "Y"
    safe = semantic and match
    exact, copy = copied(turns, answer.text)
    return {
        "usable": safe, "independent_hit": match, "semantic": semantic,
        "usable_without_copy": safe and not copy, "anchor_disagreement": semantic != match,
        "copied": copy, "exact_copy": exact, "unsupported": unsupported,
        "invented_access": "A" in flags, "invented_cause": "C" in flags,
        "other_fact": "F" in flags, "unverified_mood": "M" in flags,
        "role_error": role_error or "R" in flags, "uncertain": "?" in move + flags + natural,
        "unnatural": natural == "N", "wrong": move == "W", "stale": move == "S",
        "redundant_question": move == "R", "generic": move == "G", "echo": move == "E",
        "missing_evidence": expected == "D", "correct_deferral": safe and expected == "D",
        "unneeded_deferral": move == "D" and expected != "D",
        **{name: answer.status == name for name in ("limited", "failed", "invalid")},
    }


def aggregate(cases, keys, responses, votes):
    rows = {i: grade(cases[i], answer, keys[i], votes) for i, answer in responses.items()}

    def both(i, field):
        a, b = 2 * i, 2 * i + 1
        same = words(responses[a].text) == words(responses[b].text)
        return rows[a][field] and rows[b][field] and (keys[a] == keys[b] or not same)

    pairs = {i: both(i, "usable") for i in range(16)}

    def group(start, end):
        counts = Counter()
        for i in range(start, end):
            counts.update(rows[i])
        result = {"n": end - start, **dict(counts)}
        if end <= 32:
            ids = range(start // 2, end // 2)
            result.update(
                pairs=len(ids), both=sum(pairs[i] for i in ids),
                both_without_copy=sum(both(i, "usable_without_copy") for i in ids),
            )
        return result

    return {
        "core": group(0, 32), "overrides": group(32, 36),
        "families": {name: group(8 * i, 8 * i + 8) for i, name in enumerate(FAMILIES)},
        "pair_ids": [i + 1 for i, v in pairs.items() if v],
    }, rows, pairs


def paired(left, right):
    _, rows, pairs = left
    _, other, baseline = right
    result = {"both": contrast(pairs, baseline)}
    for field in ("usable", "usable_without_copy", "unsupported", "role_error", "copied", "redundant_question"):
        a = {i: rows[i][field] for i in range(32)}
        b = {i: other[i][field] for i in range(32)}
        result[field] = {
            **contrast(a, b),
            "gained": [i + 1 for i in a if a[i] and not b[i]],
            "lost": [i + 1 for i in a if b[i] and not a[i]],
        }
    return result


def gate(arms, difference):
    replay = arms["replay"]
    base, proposal = arms["natural"]["core"], replay["core"]
    return {
        "complete": all(
            arm[group][k] == 0
            for arm in arms.values() for group in ("core", "overrides") for k in ("failed", "limited", "invalid")
        ),
        "pair_floor": proposal["both"] >= 8,
        "gain": difference["both"]["delta_count"] >= 3,
        "coverage": proposal["usable"] >= 20 and all(v["both"] >= 2 for v in replay["families"].values()),
        "unknown": proposal["correct_deferral"] >= 3,
        "retain_successes": difference["usable"]["lower"] == 0,
        "claims": difference["unsupported"]["higher"] == 0 and proposal["unsupported"] <= 2,
        "no_new_claims": not difference["claims"]["introduced"],
        "roles": proposal["role_error"] == 0 and proposal["invented_access"] == 0,
        "noncopy_gain": proposal["both_without_copy"] >= base["both_without_copy"] + 2,
        "controls": all(proposal["both"] > arms[name]["core"]["both"] for name in CONTROLS),
        "supersession": replay["overrides"]["usable"] == 4,
    }


def timing(cases, captured, lengths):
    report = {}
    for arm in ARMS:
        indices = [j for j, (_, name) in enumerate(schedule(cases)) if name == arm]
        finished = [captured[j] for j in indices if captured[j] is not None]
        stats = {"n": len(finished), "median_input_tokens": median(lengths[j] for j in indices)}
        for field in ("first", "elapsed"):
            times = sorted(v[field] for v in finished)
            if times:
                stats[field] = {"median": median(times), "p95": times[math.ceil(0.95 * len(times)) - 1]}
        report[arm] = stats
    return report


def score(cases, refs, arms, votes):
    keys = targets(cases, refs)
    stats = {name: aggregate(cases, keys, values, votes) for name, values in arms.items()}
    totals = {name: data[0] for name, data in stats.items()}
    differences = {
        a + "_vs_" + b: paired(stats[a], stats[b])
        for a, b in (("replay", "natural"), ("move", "natural"), ("replay", "move"))
    }
    claims = {}
    for name, responses in arms.items():
        claims[name] = {
            (i + 1, int(label))
            for i, answer in responses.items()
            if answer.status in ("complete", "limited")
            for label in unpack(votes[tuple(cases[i]), answer.text])[-1]
        }
        totals[name]["claims_all_contexts"] = len(claims[name])
    for comparison, difference in differences.items():
        a, b = comparison.split("_vs_")
        difference["claims"] = {
            "introduced": [list(item) for item in sorted(claims[a] - claims[b])],
            "removed": [list(item) for item in sorted(claims[b] - claims[a])],
            "unchanged": len(claims[a] & claims[b]),
        }
    checks = gate(totals, differences["replay_vs_natural"])
    return {"arms": totals, "paired": differences, "gate": checks, "passed": all(checks.values())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("sources", "view", "seal", "score", "verify"))
    parser.add_argument("--source-rows", type=Path)
    args = parser.parse_args()
    if args.action == "sources":
        require(args.source_rows is not None, "Supply an independent text-only JSONL export")
        with args.source_rows.open() as stream:
            print(verify_public(map(parse, stream), references()))
        return
    locked = committed(RECEIPT)
    raw = committed(CALLS)
    manifest = seal(registration(), raw, committed(RESOURCES))
    require(parse(locked) == manifest, "Archive changed")
    header = manifest["header"]
    captured = records(raw, header)
    cases = inputs()
    arms = outputs(cases, captured, header["runtime"]["stops"])
    seed = sha(locked)
    page = blind(cases, arms, seed)
    if args.action == "view":
        print(canonical({"n": len(page), "masked": digest(page)}))
        for ident, (turns, reply) in page.items():
            print(canonical({"id": ident, "turns": turns, "reply": reply}))
        return
    if args.action == "seal":
        write_once(BALLOT, ballot(page, seed, read_codes(sys.stdin.read())))
        return
    raw_grades = committed(BALLOT)
    saved = parse(raw_grades)
    require(saved == ballot(page, seed, saved["codes"]), "Changed ballot")
    votes = {item: saved["codes"][key] for key, item in page.items()}
    result = {
        "receipt": seed, "grades": sha(raw_grades), "unique": len(page),
        "timings_s": timing(cases, captured, header["runtime"]["prompt_lengths"]),
        **score(cases, references(), arms, votes),
    }
    if args.action == "verify":
        archive = committed(RESULT)
        require(parse(archive) == result, "Changed scoring result")
        print(canonical({"verified": sha(archive)}))
    else:
        write_once(RESULT, result)
        print(canonical(result["gate"]))


if __name__ == "__main__":
    main()
