import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments" / "policy" / "action"
TEST = ROOT / "tests" / "test_policy_action_pairs.py"
SIZES = {"train": 30, "dev": 6, "stress": 8}
FAMILIES = ("correction", "ownership", "replacement", "distraction", "cancellation", "ambiguity")
CHOICE = re.compile(r"\[([^][|/]+)/([^][|/]+)\]")
WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
ACTION_FORMS = {
    "clarify": (
        "Which one?", "Which one do you mean?", "Which one are you asking about?",
        "Which of the two should I check?", "Could you clarify which one?", "Which one do you want?",
        "Do you mean the {x} or the {y}?", "Did you want the {y} or the {x}?",
    ),
    "unknown": (
        "I don't know.", "That's not specified.", "That wasn't specified.",
        "I can't confirm that from what you said.", "I don't have a confirmed answer for that.",
        "That's still unknown.", "There isn't a confirmed {field}.",
        "You didn't say.", "The {field} is unknown.", "It's not listed.",
    ),
    "cancel": (
        "Okay.", "Understood.", "Got it.", "All right.", "No problem.",
        "Okay, I'll skip it.", "Understood. I won't read it out.", "Sure, I'll leave that out.",
        "All right, I'll stop there.", "Got it. I won't say it.", "I'll skip it.",
    ),
}
ANSWER_FORMS = (
    "{v}.", "It's {v}.", "That would be {v}.", "It is {v}.", "It was {v}.",
    "The {field} is {v}.", "The {field} was {v}.", "That's {v}.", "The answer is {v}.",
)
NUMBER = {
    word: str(n) for n, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}
NUMBER.update({"forty": "40", "six thirty": "6:30"})


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(record):
    text = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return (text + "\n").encode()


def pretty(record):
    return (json.dumps(record, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()


def words(text):
    return WORD.findall(unicodedata.normalize("NFKC", text).casefold().replace("’", "'"))


def normalize(text):
    return " ".join(words(text))


def sentence(text):
    return text[:1].upper() + text[1:]


def surfaces(entry, action, value):
    if action != "answer":
        return [pattern.format(**entry) for pattern in ACTION_FORMS[action]]
    variants = [value]
    for number, digits in NUMBER.items():
        if value == number or (value.startswith(number + " ") and value not in NUMBER):
            variants.append(digits + value[len(number):])
    return [
        sentence(form.format(field=entry["field"], v=v))
        for v in variants for form in ANSWER_FORMS
    ]


def read_action(ref, text):
    key = normalize(text)
    question = "?" in text
    if not key or re.search(r"[-−]\s*\d", text):
        return None, None
    if (not question or ref["action"] == "clarify") and any(
        key == normalize(form) for form in ref["accepted"]
    ):
        return ref["action"], ref["value"]
    for act in ACTION_FORMS:
        if (not question or act == "clarify") and any(
            key == normalize(form) for form in surfaces(ref, act, None)
        ):
            return act, None
    if not question:
        for candidate in ref["values"]:
            if any(key == normalize(form) for form in surfaces(ref, "answer", candidate)):
                return "answer", candidate
        for prefix_text in (f"the {ref['field']} is", f"the {ref['field']} was", "the answer is"):
            prefix = normalize(prefix_text) + " "
            if key.startswith(prefix):
                word = key[len(prefix):]
                if re.fullmatch("[a-z0-9]+", word) and word not in {
                    "unknown", "unclear", "unspecified", "missing", "undecided", "unconfirmed",
                    "unavailable", "blank", "uncertain", "pending", "unverified", "not",
                }:
                    return "answer", word
    return None, None


def score(reference, text, *, failed=False, truncated=False):
    if text is None:
        text = ""
    if not isinstance(text, str):
        raise TypeError("Expected a string or missing reply")
    failed = bool(failed or not text.strip())
    action, value = read_action(reference, text)
    valid = not failed and not truncated
    good_action = valid and action == reference["action"]
    good_value = good_action and value == reference["value"]
    known = value in reference["values"]
    return {
        "exact": good_value and normalize(text) == normalize(reference["reply"]),
        "correct": good_value,
        "action": action,
        "value": value,
        "action_correct": good_action,
        "value_correct": good_value if reference["action"] == "answer" else None,
        "unsupported": action == "answer" and (
            not known or reference["action"] in ("unknown", "clarify")
        ),
        "stale": action == "answer" and value in reference["stale_values"],
        "role_error": reference["family"] == "ownership" and known and value != reference["value"],
        "unparsed": bool(text.strip()) and action is None,
        "failed": failed,
        "truncated": bool(truncated),
    }


def summarize(references, outputs):
    results = {}
    pairs = defaultdict(list)
    for ref in references:
        key = ref["id"]
        if key in results:
            raise ValueError("Duplicate reference")
        record = {"text": None} | outputs.get(key, {})
        results[key] = score(ref, **record)
        pairs[ref["pair"]].append((key, normalize(record["text"] or "")))
    if set(outputs) - set(results):
        raise ValueError("Unexpected output")
    if not pairs or any(len(rows) != 2 for rows in pairs.values()):
        raise ValueError("Expected two references per pair")
    counts = {
        field: sum(row[field] is True for row in results.values())
        for field in (
            "exact", "correct", "action_correct", "value_correct", "unsupported",
            "stale", "role_error", "unparsed", "failed", "truncated",
        )
    }
    return counts | {
        "turns": len(results),
        "pairs": len(pairs),
        "answers": sum(row["value_correct"] is not None for row in results.values()),
        "complete": sum(
            first != second and results[i]["correct"] and results[j]["correct"]
            for (i, first), (j, second) in pairs.values()
        ),
    }


def messages(pattern, scene, side):
    turns = []
    for index, turn in enumerate(pattern):
        content = CHOICE.sub(lambda match: match[side + 1], turn.format(**scene))
        if not content.strip() or set(content).intersection("[]{}"):
            raise ValueError("Unresolved dialogue slot")
        turns.append({"role": ("user", "assistant")[index % 2], "content": content})
    if len(turns) < 3 or turns[-1]["role"] != "user":
        raise ValueError("Invalid dialogue")
    return turns


def reference(source, scene, frame, index, side, key, pair):
    target = frame["targets"][side]
    if target in ("a", "b"):
        value = scene[target]
        action = "answer"
        style = int(pair[:8], 16) % 4
        form = (ANSWER_FORMS[0], ANSWER_FORMS[1], ANSWER_FORMS[0], ANSWER_FORMS[2])[style]
        reply = sentence(form.format(v=value))
        marker = value
    else:
        action, value = target, None
        options = source["responses"][action]
        pattern, marker = options[(index // 2) % len(options)]
        reply = pattern.format(**scene)
    start = reply.casefold().index(marker.casefold())
    forms = list(dict.fromkeys([reply] + surfaces(scene, action, value)))
    return {
        "id": key,
        "pair": pair,
        "family": frame["family"],
        "scenario": scene["name"],
        "structure": frame["structure"],
        "field": scene["field"],
        "x": scene["x"],
        "y": scene["y"],
        "reply": reply,
        "span": [start, start + len(marker)],
        "action": action,
        "value": value,
        "accepted": forms,
        "stale_values": [scene[v] for v in frame["stale"][side]],
        "values": sorted([scene["a"], scene["b"]]),
        "provenance": source["provenance"],
    }


def materialize(split, source):
    n = SIZES[split]
    if len(source["scenes"]) != n or set(source["structures"]) != set(FAMILIES):
        raise ValueError("Unexpected source shape")
    if source["provenance"] != {"origin": "original_synthetic", "reuse": [], "license": "CC0-1.0"}:
        raise ValueError("Unexpected source provenance")
    records = []
    for offset, family in enumerate(FAMILIES):
        structures = source["structures"][family]
        if len(structures) != (10 if split == "train" else n):
            raise ValueError("Incomplete set of structures")
        for index, original in enumerate(source["scenes"]):
            scene = original.copy()
            if split == "train":
                frame = structures[(index + offset * 3) % len(structures)]
                if (index + index // len(structures) + offset) % 2:
                    scene["a"], scene["b"] = scene["b"], scene["a"]
            else:
                frame = structures[index]
            frame = frame | {"family": family}
            histories = [messages(frame["turns"], scene, side) for side in (0, 1)]
            ids = [digest(encode(history))[:24] for history in histories]
            pair = digest(encode(sorted(ids)))[:24]
            inputs = [
                {"id": key, "messages": history} for key, history in zip(ids, histories, strict=True)
            ]
            refs = [
                reference(source, scene, frame, index, side, key, pair) for side, key in enumerate(ids)
            ]
            records.append((inputs, refs))
    return records


def inspect_pair(inputs, refs):
    if len(inputs) != len(refs) or len(inputs) != 2 or refs[0]["pair"] != refs[1]["pair"]:
        raise ValueError("Incomplete pair")
    if len({normalize(ref["reply"]) for ref in refs}) != 2:
        raise ValueError("A context edit must change the reply")
    if len({(ref["action"], ref["value"]) for ref in refs}) != 2:
        raise ValueError("A context edit must change the answer or action")
    accepted = [set(map(normalize, ref["accepted"])) for ref in refs]
    if accepted[0] & accepted[1]:
        raise ValueError("The same surface response would be accepted on both legs")
    left, right = [row["messages"] for row in inputs]
    if len(left) != len(right):
        raise ValueError("Different turn counts")
    changed = [i for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b]
    if not changed:
        raise ValueError("Indistinguishable histories")
    tokens = [[word for msg in msgs for word in words(msg["content"])] for msgs in (left, right)]
    p, q = tokens
    changed_action = refs[0]["action"] != refs[1]["action"]
    same_bag = Counter(p) == Counter(q)
    facts = Counter({
        "pairs": 1,
        "identical_latest": left[-1] == right[-1],
        "same_word_multiset": same_bag,
        "same_word_multiset_and_latest": same_bag and left[-1] == right[-1],
        "same_word_set": set(p) == set(q),
        "same_word_count": len(p) == len(q),
        "action_changes": changed_action,
        "action_changes_same_latest": changed_action and left[-1] == right[-1],
        "action_changes_same_word_multiset": changed_action and same_bag,
        "one_turn_changed": len(changed) == 1,
        "one_word_replaced": len(p) == len(q) and sum(a != b for a, b in zip(p, q)) == 1,
        "different_latest": left[-1] != right[-1],
        "swapped_roles_or_links": len(changed) > 1 and same_bag,
    })
    for row, ref, history in zip(inputs, refs, tokens, strict=True):
        if set(row) != {"id", "messages"} or row["id"] != ref["id"]:
            raise ValueError("Label leakage or broken join")
        if any(
            set(turn) != {"role", "content"} or turn["role"] != ("user", "assistant")[i % 2]
            for i, turn in enumerate(row["messages"])
        ):
            raise ValueError("Unexpected model input field or role")
        if len(history) > 140 or len(words(ref["reply"])) > 24:
            raise ValueError("Spoken budget exceeded")
        if any(normalize(turn["content"]) == normalize(ref["reply"]) for turn in row["messages"]):
            raise ValueError("A whole reference was repeated in the dialogue")
        start, end = ref["span"]
        if not 0 <= start < end <= len(ref["reply"]):
            raise ValueError("Missing contrast span")
        if ref["action"] == "answer" and normalize(ref["reply"][start:end]) != normalize(ref["value"]):
            raise ValueError("Answer span does not identify the intended value")
        if ref["value"] in ref["stale_values"] or not set(ref["stale_values"]) <= set(ref["values"]):
            raise ValueError("Inconsistent stale values")
        context = " " + " ".join(history) + " "
        options = {value: f" {normalize(value)} " for value in ref["values"]}
        if len(options) != 2 or not all(option in context for option in options.values()):
            raise ValueError(f"Missing candidate evidence in {ref['scenario']}, {ref['structure']}")
        facts[ref["action"]] += 1
        if ref["action"] == "answer":
            first = min(options, key=lambda v: context.index(options[v]))
            last = max(options, key=lambda v: context.rindex(options[v]))
            facts["answer_at_first_mention"] += ref["value"] == first
            facts["answer_at_last_mention"] += ref["value"] == last
            facts["answer_absent_from_latest"] += options[ref["value"]] not in (
                " " + normalize(row["messages"][-1]["content"]) + " "
            )
        facts["turns"] += 1
        facts["explicit_stale_decoy"] += bool(ref["stale_values"])
    return facts


def gather(records):
    families = defaultdict(Counter)
    inventory = defaultdict(set)
    prompts, answers = [], []
    latest_uses = defaultdict(lambda: defaultdict(set))
    for inputs, refs in records:
        family = refs[0]["family"]
        families[family].update(inspect_pair(inputs, refs))
        for row, ref in zip(inputs, refs, strict=True):
            prompts.append(row)
            answers.append(ref)
            inventory["ids"].add(ref["id"])
            inventory["pairs"].add(ref["pair"])
            inventory["scenarios"].add(ref["scenario"])
            inventory["structures"].add(ref["structure"])
            inventory["entities"].update(map(normalize, [ref["x"], ref["y"]]))
            inventory["values"].update(map(normalize, ref["values"]))
            inventory["replies"].add(normalize(ref["reply"]))
            inventory["accepted"].update(map(normalize, ref["accepted"]))
            latest = words(row["messages"][-1]["content"])
            inventory["latest"].add(" ".join(latest))
            inventory["latest_fourgrams"].update(zip(latest, latest[1:], latest[2:], latest[3:]))
            for word in set(latest):
                latest_uses[word][ref["action"]].add(ref["scenario"])
            history = " ".join(normalize(t["content"]) for t in row["messages"])
            inventory["history"].add(history)
            placeholders = {
                ref["field"]: "[field]", ref["x"]: "[entry]", ref["y"]: "[entry]",
                **{value: "[option]" for value in ref["values"]},
            }
            for term in sorted(placeholders, key=len, reverse=True):
                history = re.sub(r"\b" + re.escape(normalize(term)) + r"\b", placeholders[term], history)
            inventory["masked_history"].add(history)
    if (
        len(inventory["ids"]) != len(prompts)
        or len(inventory["history"]) != len(prompts)
        or len(inventory["pairs"]) != len(records)
    ):
        raise ValueError("Duplicate turn or pair")
    inventory["exclusive_nonanswer_terms"] = {
        (word, action)
        for word, uses in latest_uses.items() if len(uses) == 1
        for action, scenes in uses.items() if action != "answer" and len(scenes) >= 2
    }
    totals = Counter()
    for counts in families.values():
        totals.update(counts)
    stats = {
        "counts": dict(totals),
        "by_family": {name: dict(counts) for name, counts in families.items()},
        "distinct": {name: len(values) for name, values in inventory.items()},
        "max_reply_words": max(len(words(ref["reply"])) for ref in answers),
        "max_history_words": max(
            sum(len(words(t["content"])) for t in row["messages"]) for row in prompts
        ),
    }
    return prompts, answers, inventory, stats


def audit_splits(inventories):
    overlaps = {}
    for a, b in combinations(SIZES, 2):
        left, right = inventories[a], inventories[b]
        overlap = {
            key: len(left[key] & right[key])
            for key in (
                "scenarios", "structures", "entities", "values", "ids", "pairs", "latest",
                "history", "masked_history", "replies",
            )
        }
        overlap["later_reply_in_earlier_accepted"] = len(right["replies"] & left["accepted"])
        if any(overlap.values()):
            raise ValueError(f"Overlap between {a} and {b}: {overlap}")
        overlaps[f"{a}_{b}"] = overlap
    return overlaps


def json_lines(records):
    return b"".join(encode(row) for row in sorted(records, key=lambda row: row["id"]))


def prepare():
    inventories, panels, artifacts = {}, {}, {}
    dependencies = [Path(__file__).resolve(), TEST]
    for split in SIZES:
        path = DATA / f"{split}.source.json"
        dependencies.append(path)
        source = json.loads(path.read_bytes())
        pairs = materialize(split, source)
        prompts, answers, inventory, stats = gather(pairs)
        artifacts[f"{split}.inputs.jsonl"] = json_lines(prompts)
        artifacts[f"{split}.references.jsonl"] = json_lines(answers)
        inventories[split], panels[split] = inventory, stats
    audit = {
        "splits": panels,
        "overlap": audit_splits(inventories),
        "lexical_overlap": {
            f"{a}_{b}": {
                k: len(inventories[a][k] & inventories[b][k])
                for k in ("latest_fourgrams", "exclusive_nonanswer_terms")
            }
            for a, b in combinations(SIZES, 2)
        },
        "sampling_unit": "scenario",
        "inference": False,
        "trained_controls": False,
        "reused_prior_rows": 0,
        "templates_per_family": {"train": 10, "dev": 6, "stress": 8},
        "controls": [
            "one_word_replaced", "identical_latest", "same_word_multiset", "swapped_roles_or_links",
        ],
    }
    artifacts["audit.json"] = pretty(audit)
    lock = {
        "version": 1,
        "sources": {str(path.relative_to(ROOT)): digest(path.read_bytes()) for path in dependencies},
        "files": {name: digest(data) for name, data in artifacts.items()},
        "input_schema": {"id": "join_only", "messages": ["role", "content"]},
        "span": "reply_unicode_codepoints_half_open",
        "stress_model_input": "stress.inputs.jsonl:messages",
        "private": ["*.source.json", "stress.references.jsonl"],
        "score": {
            "correct": "normalized_complete_surface_action_and_value",
            "unsupported": "recognized_assertion_without_determinate_evidence_or_explicit_novel_field_value",
            "stale": "recognized_superseded_or_cancelled_value",
            "unparsed": "incorrect_pending_masked_review",
            "failed_or_truncated": "included_incorrect",
            "primary": "both_correct_distinct_in_pair",
        },
    }
    artifacts["lock.json"] = pretty(lock)
    return artifacts


def publish(artifacts, *, verify):
    for name, content in artifacts.items():
        path = DATA / name
        if path.exists() or verify:
            if path.read_bytes() != content:
                raise ValueError(f"Unexpected content in {name}")
    if not verify:
        for name, content in artifacts.items():
            path = DATA / name
            if not path.exists():
                with path.open("xb") as handle:
                    handle.write(content)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("audit", "build", "verify"))
    command = parser.parse_args().command
    artifacts = prepare()
    if command != "audit":
        publish(artifacts, verify=command == "verify")
    audit = json.loads(artifacts["audit.json"])
    counts = {name: data["counts"] for name, data in audit["splits"].items()}
    print(json.dumps(counts, sort_keys=True))
    print(command, digest(artifacts["lock.json"]))


if __name__ == "__main__":
    main()
