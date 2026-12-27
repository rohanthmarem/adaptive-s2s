import hashlib
import json
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

DIRECTORY = Path("experiments/policy/reply")
PROTOCOL = json.loads((DIRECTORY / "protocol.json").read_bytes())
PLAN_PATH = Path("experiments/encoder_v6/reply_plan.json")
PLAN = json.loads(PLAN_PATH.read_bytes())
LABELS = PROTOCOL["affect"]["hypothetical_order"]
ARMS = tuple(
    arm
    for study in PLAN["studies"]
    for arm in PLAN["studies"][study] + PLAN["controls"][study]
)
PHASES = ("content", "affect")
CONTROL = re.compile(r"<\||</?think>|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", re.I)


class AuditError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def fingerprint(value):
    return sha(canonical(value).encode())


def checked_object(items):
    result = dict(items)
    require(len(result) == len(items), "Duplicate JSON field")
    return result


def parse(raw):
    return json.loads(raw, object_pairs_hook=checked_object)


def valid_history(item):
    if isinstance(item, str):
        return bool(item.strip()) and not re.search(r"\bcremad_", item, re.I)
    if isinstance(item, list):
        return bool(item) and all(map(valid_history, item))
    return (
        isinstance(item, dict)
        and bool(item)
        and set(item) <= {"role", "content", "speaker", "text", "user", "assistant"}
        and all(map(valid_history, item.values()))
    )


def validate_panel(panel, expected):
    require(set(panel) == {"clips", "pairs", "expressive_pairs"}, "Unexpected panel fields")
    clips = panel["clips"]
    require(isinstance(clips, list) and len(clips) == expected["clips"], "Wrong clip count")
    actors, contexts = set(), {}
    for clip in clips:
        require(
            set(clip) == {"script_id", "speaker", "history", "script_text", "delivery"},
            "Unexpected clip fields",
        )
        script, actor = clip["script_id"], clip["speaker"]
        context = (canonical(clip["history"]), clip["script_text"])
        require(
            re.fullmatch(r"cremad_[A-Z]{3}", script)
            and re.fullmatch(r"cremad_1\d{3}", actor)
            and valid_history(clip["history"])
            and isinstance(clip["script_text"], str)
            and clip["script_text"].strip()
            and clip["delivery"] in LABELS
            and contexts.setdefault(script, context) == context,
            "Invalid public dialogue or inconsistent context",
        )
        actors.add(actor)
    require(
        len(actors) == expected["speakers"]
        and len(contexts) == len(set(contexts.values())) == expected["scripts"],
        "Wrong actor or context inventory",
    )
    for field in ("pairs", "expressive_pairs"):
        rows = panel[field]
        require(isinstance(rows, list) and len(rows) == expected[field], "Wrong pair count")
        for row in rows:
            require(
                isinstance(row, list)
                and len(row) == 2
                and all(type(i) is int and 0 <= i < len(clips) for i in row),
                "Invalid pair index",
            )
            a, b = (clips[i] for i in row)
            require(
                a["speaker"] == b["speaker"]
                and a["script_id"] == b["script_id"]
                and (a["delivery"] == "neutral") == (field == "pairs")
                and b["delivery"] != "neutral"
                and a["delivery"] != b["delivery"],
                "Unmatched comparison",
            )
    groups = defaultdict(list)
    for i, j in panel["pairs"]:
        groups[i].append(j)
    require(
        set(groups) == {i for i, c in enumerate(clips) if c["delivery"] == "neutral"}
        and sorted(j for _, j in panel["pairs"])
        == [i for i, c in enumerate(clips) if c["delivery"] != "neutral"],
        "Missing or repeated clips",
    )
    require(
        sorted(tuple(sorted(row)) for row in panel["expressive_pairs"])
        == sorted(pair for rows in groups.values() for pair in combinations(sorted(rows), 2)),
        "Incomplete expressive pairs",
    )


def validate_export(data, locks, expected=None):
    require(set(data) == {"test", "replies", "train", "locks"}, "Wrong export fields")
    require(data["locks"] == locks, "Unbound prediction or test lock")
    require(PLAN["labels"] == LABELS and len(set(ARMS)) == len(ARMS) == 12, "Plan mismatch")
    validate_panel(data["test"], PLAN["cohort"]["test"] if expected is None else expected)
    require(set(data["replies"]) == set(ARMS), "Missing or unknown control")
    n = len(data["test"]["clips"])
    for result in data["replies"].values():
        require(
            set(result) == {"texts", "limited"}
            and all(isinstance(v, list) and len(v) == n for v in result.values())
            and all(isinstance(t, str) for t in result["texts"])
            and all(type(v) is bool for v in result["limited"]),
            "Invalid generation or limit flag",
        )


def display_key(clip, text):
    return canonical(clip["history"]), clip["script_text"], text


def screened(text):
    return not text.strip() or bool(CONTROL.search(text))


def mask(data, phase):
    require(phase in PHASES, "Unknown review phase")
    keys = {
        display_key(clip, text)
        for result in data["replies"].values()
        for clip, text in zip(data["test"]["clips"], result["texts"], strict=True)
        if not screened(text)
    }
    ordered = sorted(keys, key=lambda key: fingerprint(["policy_reply_v1", phase, key]))
    return {f"{phase[0].upper()}{i:04d}": key for i, key in enumerate(ordered, 1)}


def display(rows):
    for ident, (history, script, text) in rows.items():
        yield {"id": ident, "history": json.loads(history), "script_text": script, "reply": text}


def read_codes(raw):
    result = {}
    for token in raw.split():
        ident, sep, code = token.partition(":")
        require(sep and ident not in result, "Malformed or duplicate grade")
        result[ident] = code
    return result


def validate_codes(rows, phase, codes):
    require(phase in PHASES and codes.keys() == rows.keys(), "Missing or unknown grade ID")
    for code in codes.values():
        if phase == "content":
            valid = (
                len(code) == 2
                and code[0] in PROTOCOL["content"]["move"]
                and code[1] in PROTOCOL["content"]["factual_flag"]
            )
        else:
            valid = (
                len(code) == len(LABELS)
                and all(c in PROTOCOL["affect"]["codes"] for c in code)
                and set(code) != {"T"}
            )
        require(valid, "Invalid grade")


def unmask(data, grades):
    indexed = {}
    for phase in PHASES:
        rows = mask(data, phase)
        validate_codes(rows, phase, grades[phase])
        indexed[phase] = {key: grades[phase][ident] for ident, key in rows.items()}
    return {key: (code, indexed["affect"][key]) for key, code in indexed["content"].items()}
