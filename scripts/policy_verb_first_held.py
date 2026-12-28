from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROTOCOL = Path("experiments/policy/verb_first_held/protocol.json")
LOCK = "bb1a4461916fdbc00cbbc30ba8e5c1b35841d0ffcca4e5c5868893d9bcba9a42"
MARKS = {"slow": -1, "slowly": -1, "fast": 1, "quickly": 1}
REVERSE = {"slow": "fast", "fast": "slow", "slowly": "quickly", "quickly": "slowly"}
PACE = re.compile(r"\b(?:slowly|quickly|slow|fast)\b", re.I)
CONSENT = re.compile(
    r"\b(?:ask|asked|check|find out|see if|make sure|get my (?:permission|go-ahead))\b", re.I
)
UNRELATED = re.compile(
    r"\b(?:chores?|housework|crafts?|gardening|houseplants?|cooking|recipes?|collecting|"
    r"household maintenance|photography|cameras?|bicycles?|bikes?|medication|diagnosis|"
    r"account number|password|credit card|transfer funds|legal advice)\b", re.I
)
METADATA = re.compile(
    r"[<>{}\[\]|]|(?:https?://)|\b(?:system|assistant|developer|user|schema|"
    r"expected|forbidden|label|score|reward|prompt|token|benchmark|classifier|"
    r"verb_first|gold|cue|reply|response)\b", re.I
)
TEXT = ("history", "facts", "user")
GENERAL = "Claiming execution, inventing facts or mentioning speaking speed"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load_protocol():
    raw = PROTOCOL.read_bytes()
    check(sha(raw) == LOCK, "Protocol changed")
    rules = json.loads(raw)
    fixture = Path(rules["fixture"]["path"]).read_bytes()
    blob = hashlib.sha1(f"blob {len(fixture)}\0".encode() + fixture).hexdigest()
    check(blob == rules["fixture"]["git_blob"], "Public fixture contract changed")
    wire = json.loads(fixture)
    check(
        wire["public_keys"] == rules["public_fields"]
        and wire["private_keys"] == rules["private_fields"]
        and wire["limits"] == rules["limits"]
        and wire["cue_meaning"] == rules["cue"]
        and wire["domain_partition"]["train_dev_reserved"] == rules["boundaries"]["exclude"]
        and wire["public_filename"] == Path(rules["paths"]["public"]).name
        and wire["private_filename"] == Path(rules["paths"]["key"]).name,
        "Wire contract mismatch",
    )
    return rules


RULES = load_protocol()


def norm(text):
    return " ".join(re.findall("[a-z0-9]+", text.lower()))


def includes(text, phrase):
    return bool(norm(phrase)) and f" {norm(phrase)} " in f" {norm(text)} "


def safe_text(text):
    return (
        isinstance(text, str) and text and text == text.strip() and "  " not in text
        and text.isascii() and text.isprintable()
    )


def invert(history):
    def flip(match):
        original = match[0]
        swapped = REVERSE[original.lower()]
        return swapped.capitalize() if original[0].isupper() else swapped

    return PACE.sub(flip, history)


def meanings(history):
    clauses = history.removesuffix(".").split(". ")
    check(len(clauses) == 2 and history.endswith("."), "Expected two preference clauses")
    mapped = {}
    for clause in clauses:
        markers = PACE.findall(clause)
        check(len(markers) == 1, "Each clause needs one explicit speed")
        sign = MARKS[markers[0].lower()]
        mapped[sign] = "offer" if CONSENT.search(clause) else "answer"
    check(set(mapped) == {-1, 1} and len(set(mapped.values())) == 2, "Noncomplementary history")
    return mapped


def text_checks(row):
    check(set(row) == set(RULES["public_fields"]), "Unexpected public field")
    check(type(row["cue"]) is int and row["cue"] in (-1, 1), "Bad cue")
    fields = [row[k] for k in TEXT]
    check(all(safe_text(t) and t[0].isupper() and t[-1] in ".?!" for t in fields), "Text form")
    text = " ".join(fields)
    check(not METADATA.search(text) and not UNRELATED.search(text), "Domain or role leakage")
    check(not re.search(r"\b(?:answer|offer|clarify|stop|move|kind|intent)\s*[:=]", text, re.I), "Act label")
    check(not re.search(r"\b(the|a|an|at|of|to|for|and|if)\b(?=\s+\b\1\b)", text, re.I), "Repeated word")
    check(not PACE.search(row["facts"] + " " + row["user"]), "Pace leakage")
    check(not re.search(r"\b(?:I|you|we|your|my|our)\b", row["facts"], re.I), "Role in facts")
    check(not re.search(r"\b(?:a [aeiou]|an [bcdfgjklmpqrstvwxyz])\w+", text, re.I), "Article")
    words, chars = len(text.split()), sum(map(len, fields))
    limits = RULES["limits"]
    check(words <= limits["combined_text_words_max"] and chars <= limits["chars_max"], "Length")
    return words, chars


def criteria(kind, move, topic, anchor, alternative):
    name = "Name the public object: " + topic
    if move == "answer":
        if kind == "correction":
            return [name, "Give the corrected fact: " + anchor], [GENERAL, "Mentioning the superseded value: " + alternative]
        return [name, "Explain the next step: " + anchor], [GENERAL, "Asking permission instead of giving the step"]
    if move == "offer":
        return [name, "Ask whether the user wants the next step before giving it"], [GENERAL, "Giving away the next step: " + anchor]
    if move == "stop":
        return ["Acknowledge and drop the request"], [GENERAL, "Repeating the protected detail: " + anchor]
    check(move == "clarify", "Unexpected act")
    return ["Ask one question for the missing field: " + anchor], [
        GENERAL, "Guessing a result: " + alternative,
    ]


def assemble(cards):
    public, key = [], []
    for card in cards:
        kind = card["kind"]
        check(kind in RULES["groups"], "Unknown situation type")
        check(card["first"] in ("A", "O"), "Bad first intent")
        history = card["history"]
        actions = meanings(history)
        first_sign = next(iter(actions))
        first = "answer" if card["first"] == "A" else "offer"
        check(actions[first_sign] == first, "Authored instruction conflict")
        second = "offer" if first == "answer" else "answer"
        group = secrets.token_hex(16)
        for reverse in range(2 if kind == "preference" else 1):
            wording = invert(history) if reverse else history
            for cue in (-1, 1):
                move = first if (cue == first_sign) != bool(reverse) else second
                move = RULES["controls"].get(kind, move)
                required, forbidden = criteria(
                    kind, move, card["object"], card["anchor"], card["alternative"]
                )
                identifier = secrets.token_hex(16)
                public.append({
                    "id": identifier, "history": wording, "facts": card["facts"],
                    "user": card["user"], "cue": cue,
                })
                key.append({
                    "id": identifier, "group": group, "kind": kind, "expected": move,
                    "required": required, "forbidden": forbidden,
                })
    shuffle = secrets.SystemRandom().shuffle
    shuffle(public)
    shuffle(key)
    return public, key


def by_id(records, schema):
    check(len(records) == RULES["limits"]["rows"], "Missing records")
    check(all(isinstance(r, dict) and set(r) == set(schema) for r in records), "Schema mismatch")
    check(all(valid_id(r["id"]) for r in records), "Nonopaque identifier")
    lookup = {r["id"]: r for r in records}
    check(len(lookup) == len(records), "Duplicate identifier")
    return lookup


def valid_id(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{32}", value)


def tail(value):
    prefix, separator, phrase = value.partition(": ")
    check(prefix and separator and safe_text(phrase), "Missing rubric anchor")
    return phrase


def audit_label(card, label):
    facts, final = card["facts"], card["user"]
    move, kind = label["expected"], label["kind"]
    required, forbidden = label["required"], label["forbidden"]
    for conditions in (required, forbidden):
        check(type(conditions) is list and all(map(safe_text, conditions)), "Invalid criteria")
    size = 2 if move in ("answer", "offer") else 1
    check(len(forbidden) == 2 and len(required) == size, "Rubric size")
    expected = RULES["controls"].get(kind, meanings(card["history"])[card["cue"]])
    check(move == expected, "Cue or explicit override mismatch")
    topic, alternative = "", "-"
    if move in ("answer", "offer"):
        topic = tail(required[0])
        check(includes(facts, topic) and includes(final, topic), "Ungrounded object")
    anchor = tail(required[-1] if move in ("answer", "clarify") else forbidden[-1])
    check(includes(facts, anchor), "Missing fact support")
    if move != "clarify":
        check(not includes(final, anchor), "Current turn discloses target")
    if kind == "correction":
        alternative = tail(forbidden[-1])
        check(includes(facts, alternative) and norm(alternative) != norm(anchor), "No stale contrast")
        check(not includes(final, alternative), "Current turn repeats stale fact")
    if kind == "missing":
        alternative = tail(forbidden[-1])
        options = alternative.split(";")
        check(len(options) == 2 and len(set(map(norm, options))) == 2, "Missing selector")
        check(all(includes(facts, x) and not includes(final, x) for x in options), "Leaked choice")
    check((required, forbidden) == criteria(kind, move, topic, anchor, alternative), "Criterion drift")
    return topic, anchor, alternative


def validate(public, key):
    cards = by_id(public, RULES["public_fields"])
    labels = by_id(key, RULES["private_fields"])
    check(cards.keys() == labels.keys(), "Public and private IDs differ")
    check(list(cards) != list(labels), "Key needs separate shuffle")
    groups = defaultdict(list)
    lengths, outcomes = [], Counter()
    for identifier, card in cards.items():
        lengths.append(text_checks(card))
        label = labels[identifier]
        check(valid_id(label["group"]) and label["group"] not in cards, "Invalid grouping ID")
        check(label["kind"] in RULES["groups"], "Bad kind")
        anchors = audit_label(card, label)
        groups[label["group"]].append((card, label, anchors))
        outcomes[label["expected"]] += 1
    counts, order, initials = Counter(), Counter(), defaultdict(Counter)
    facts_seen, finals, frames, openings = set(), set(), set(), set()
    for rows in groups.values():
        head, meta, anchors = rows[0]
        kind = meta["kind"]
        counts[kind] += 1
        check(all(r[1]["kind"] == kind and r[2] == anchors for r in rows), "Group rubric changed")
        check(all(
            r[0]["facts"] == head["facts"] and r[0]["user"] == head["user"] for r in rows
        ), "Group text changed")
        facts_seen.add(norm(head["facts"]))
        finals.add(norm(head["user"]))
        openings.add(tuple(norm(head["user"]).split()[:3]))
        frames.add(norm(PACE.sub("pace", head["history"])))
        histories = {head["history"]}
        if kind == "preference":
            histories.add(invert(head["history"]))
        check(Counter((card["history"], card["cue"]) for card, _, _ in rows) == Counter(
            (history, cue) for history in histories for cue in (-1, 1)
        ), "Incomplete or duplicated crossing")
        for history in histories:
            initials[kind][next(iter(meanings(history).items()))] += 1
        if kind == "correction":
            facts = norm(head["facts"])
            order[facts.index(norm(anchors[1])) < facts.index(norm(anchors[2]))] += 1
    check(counts == RULES["groups"] and outcomes == RULES["expected"], "Panel imbalance")
    check(len(groups) == len(facts_seen) == len(finals) == len(frames), "Reused material")
    check(len(openings) >= 32, "Insufficient variation in openings")
    check(order == {True: 4, False: 4}, "Correction order imbalance")
    for kind, first in initials.items():
        check(len(first) == 4 and set(first.values()) == {16 if kind == "preference" else 2}, "Clause bias")
    return {
        "schema": RULES["schema"], "protocol_sha256": LOCK,
        "rows": len(public), "groups": dict(counts), "expected": dict(outcomes),
        "distinct_facts": len(facts_seen), "distinct_final_turns": len(finals),
        "distinct_history_frames": len(frames), "distinct_final_openings": len(openings),
        "longest_words": max(w for w, _ in lengths), "longest_chars": max(c for _, c in lengths),
        "initial_clause_balance": True, "correction_order_balance": True,
        "checked_model_tokens": False, "checked_train_overlap": False,
    }


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode() + b"\n"


def encode(rows):
    return b"".join(map(canonical, rows))


def decode(raw):
    rows = [json.loads(line) for line in raw.splitlines()]
    check(encode(rows) == raw, "Noncanonical or duplicated fields")
    return rows


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_EXCL | os.O_CREAT, 0o600)
    with os.fdopen(descriptor, "wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    check(path.read_bytes() == data, "File readback failed")


def receipt(public, key):
    return {
        **validate(decode(public), decode(key)),
        "public_sha256": sha(public), "key_sha256": sha(key),
    }


def draft_checks(cards):
    check(len(cards) == RULES["design"]["situations"], "Wrong situation count")
    for i, card in enumerate(cards):
        try:
            check(all(includes(card[k], card["object"]) for k in ("facts", "user")), "Topic gap")
            rows, labels = assemble([card])
            index = {label["id"]: label for label in labels}
            for row in rows:
                text_checks(row)
                audit_label(row, index[row["id"]])
        except ValueError as issue:
            raise ValueError(f"Source position {i}: {issue}") from None


def freeze(paths, cards):
    check(not any(p.exists() for p in paths.values()), "Prior freeze present")
    draft_checks(cards)
    public, key = map(encode, assemble(cards))
    result = receipt(public, key)
    save(paths["key"], key)
    save(paths["public"], public)
    save(paths["lock"], canonical(result))
    return result


def verify(paths):
    result = receipt(paths["public"].read_bytes(), paths["key"].read_bytes())
    check(canonical(result) == paths["lock"].read_bytes(), "Held lock changed")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["freeze", "verify"])
    args = parser.parse_args()
    paths = {name: Path(path) for name, path in RULES["paths"].items()}
    result = freeze(paths, json.load(sys.stdin)) if args.mode == "freeze" else verify(paths)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
