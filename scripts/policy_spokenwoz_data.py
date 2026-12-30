from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


PLAN = Path("experiments/policy/spokenwoz/plan.json")
PROTOCOL = "f23e91345f295bb3f486900d4b5a252aec2469c2a2288490fb71f4e5f70052dd"


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def registration():
    raw = PLAN.read_bytes()
    if digest(raw) != PROTOCOL:
        raise ValueError("Unregistered P87 specification")
    return json.loads(raw)


SPEC = registration()
POP = SPEC["population"]
HEADS = tuple(SPEC["predict"]["heads"])
WORD = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]")
DIGITS = re.compile(r"\d+")
SPACE = re.compile(r"[ \r\n\t]*")
SENSITIVE = frozenset((
    "phone", "phonenumber", "telephone", "name", "fullname", "firstname", "lastname", "addr", "address",
    "adress", "postcode", "post", "zip", "zipcode", "id", "idnumber", "trainid", "email", "mail",
    "platenumber", "plate", "license", "licence", "ref", "reference", "account", "contact", "card",
))
CONTACT = re.compile(
    r"@|https?://|www\.|\b(?:e[\s-]?mail|phone|mobile|telephone|fax|post\s?code|zip\s?code|"
    r"address|reference|confirmation code|booking (?:id|number)|card number|plate|passport|"
    r"license|licence|identification|id number|social security|call me|contact me|text me|"
    r"my name|your name|last name|first name|full name|surname|i live at|my home|my office|"
    r"my number|my contact|my id|my details|my account|my registration|my date of birth|"
    r"your number|your contact|your id|your details|your account|bank account|date of birth|"
    r"named|speaking with|speaking to|spell (?:it|that|your)|at sign|dot com|dot net|"
    r"mr|mrs|miss|ms|dr)\b|"
    r"\b[a-z]{1,2}\d[a-z\d]?\s*\d[a-z]{2}\b|\b[a-z]*\d{4,}[a-z]*\b|"
    r"(?<!\w)(?:\d[\s()./-]*){6}|"
    r"\b(?:[a-z]\s+){3}[a-z]\b|"
    r"\b(?:(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|double|triple|\d)\b[\s,.-]*){4}|"
    r"\b\d+\s+(?:[\w'’-]+\s+){1,4}(?:street|road|drive|lane|avenue|court|terrace|place)\b|"
    r"(?:^|\s)(?:user|agent|speaker|caller|assistant|system)\s*[:=]|"
    r"<\||[<\[]\s*(?:system|agent|assistant|caller|user|slot|speaker)\s*[>\]]|"
    r"\[[^\]]*(?:[:_]|profile)[^\]]*\]",
    re.IGNORECASE,
)
ROLE = {
    "user": "user", "caller": "user", "usr": "user", "customer": "user",
    "system": "agent", "sys": "agent", "agent": "agent", "assistant": "agent", "operator": "agent",
}


def pairs(items):
    mapping = dict(items)
    if len(mapping) != len(items):
        raise ValueError("Duplicate JSON key")
    return mapping


def number(raw):
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("Nonfinite JSON number")
    return value


DECODER = json.JSONDecoder(object_pairs_hook=pairs, parse_float=number, parse_constant=number)


def dialogues(raw, expected):
    text = raw.decode("utf-8")
    names = set()
    pos = SPACE.match(text).end()
    if text[pos:pos + 1] != "{":
        raise ValueError("Expected a JSON object of calls")
    pos = SPACE.match(text, pos + 1).end()
    while text[pos:pos + 1] != "}":
        name, pos = DECODER.raw_decode(text, pos)
        if type(name) is not str or not name or name in names or len(names) >= expected:
            raise ValueError("Invalid call identifier or count")
        names.add(name)
        pos = SPACE.match(text, pos).end()
        if text[pos:pos + 1] != ":":
            raise ValueError("Expected a dialogue")
        value, pos = DECODER.raw_decode(text, SPACE.match(text, pos + 1).end())
        if type(value) is not dict:
            raise ValueError("Invalid dialogue")
        yield value
        pos = SPACE.match(text, pos).end()
        if text[pos:pos + 1] == "}":
            break
        if text[pos:pos + 1] != ",":
            raise ValueError("Missing call separator")
        pos = SPACE.match(text, pos + 1).end()
        if text[pos:pos + 1] == "}":
            raise ValueError("Trailing separator")
    if len(names) != expected or SPACE.match(text, pos + 1).end() != len(text):
        raise ValueError("Wrong fixed test membership or trailing content")


def normal(name):
    if not isinstance(name, str):
        raise ValueError("Invalid annotation identifier")
    return "".join(ch for ch in name.casefold() if ch.isalnum())


def field_name(domain, key, section="semi"):
    domain, key = normal(domain), normal(key)
    if domain not in POP["domains"]:
        return None
    key = POP["aliases"].get(key, key)
    if key == "day" and (normal(section) == "book" or domain in ("hotel", "restaurant")):
        key = "bookday"
    return key if key in POP["fields"] else None


def mask(text):
    return DIGITS.sub("0", " ".join(text.split()))


def words(text):
    return tuple(word.casefold() for word in WORD.findall(text))


@dataclass(frozen=True, slots=True)
class Prompt:
    history: str
    request: str

    def encoded(self):
        return canonical({"history": self.history, "request": self.request})

    def key(self):
        return digest(self.encoded())

    def latest(self):
        return Prompt(self.history.rsplit("\n", 1)[-1], self.request)


def unpack(raw):
    result, previous = [], ""
    for line in raw.splitlines(keepends=True):
        obj = DECODER.decode(line.decode("ascii"))
        if type(obj) is not dict or set(obj) != {"history", "request"} or any(type(x) is not str for x in obj.values()):
            raise ValueError("Side information in blind packets")
        prompt = Prompt(**obj)
        parts = prompt.history.split("\n")
        current = digest(line)
        if (
            prompt.encoded() != line or current <= previous or len(parts) > 3
            or any(mask(text) != text for text in (*parts, prompt.request))
        ):
            raise ValueError("Invalid masked prompt encoding or order")
        previous = current
        result.append(prompt)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class Turn:
    role: str
    text: str
    acts: tuple
    metadata: dict
    spans: list
    field: tuple[str, str] | None
    unsafe: bool


@dataclass(frozen=True, slots=True)
class Window:
    kind: str
    start: int
    cells: tuple[Prompt, ...]


def tag(name):
    if type(name) is not str or name.count("-") != 1:
        raise ValueError("Expected domain-intent act name")
    domain, intent = map(normal, name.split("-"))
    if not domain or not intent:
        raise ValueError("Empty act component")
    return domain, intent


def annotations(acts):
    if type(acts) is not dict:
        raise ValueError("Expected act mapping")
    for name, args in acts.items():
        domain, intent = tag(name)
        if type(args) is not list:
            raise ValueError("Expected act arguments")
        for arg in args:
            if type(arg) is not list or len(arg) != 2 or type(arg[0]) is not str:
                raise ValueError("Invalid act pair")
            yield domain, intent, normal(arg[0]), arg


def private_span(span):
    if type(span) is not list or len(span) < 2 or not all(type(x) is str for x in span[:2]):
        return True
    return "profile" in normal(span[0]) or normal(span[1]) in SENSITIVE


def read_turns(dialog, counts, schemas):
    log = dialog.get("log")
    if isinstance(log, dict) and set(log) == {str(i) for i in range(len(log))}:
        log = [log[str(i)] for i in range(len(log))]
    if type(log) is not list or not log:
        raise ValueError("Missing or unordered log")
    turns = []
    protect_next = False
    for row in log:
        if type(row) is not dict or type(row.get("metadata")) is not dict or type(row.get("text")) is not str:
            raise ValueError("Invalid turn")
        role = "agent" if row["metadata"] else "user"
        counts[role] += 1
        if turns and turns[-1].role == role:
            counts["same_role_neighbors"] += 1
        for name in ("role", "speaker"):
            if name in row:
                if ROLE.get(normal(row[name])) != role:
                    raise ValueError("Speaker and state anchor disagree")
                counts["explicit_" + name] += 1
        keys = row.keys() & {"dialog_act", "dialogue_act"}
        schemas.update(keys)
        if len(keys) != 1 or len(schemas) != 1:
            raise ValueError("Ambiguous dialogue act schema")
        acts = row[next(iter(keys))]
        args = tuple(annotations(acts))
        spans = row.get("span_info", [])
        if type(spans) is not list:
            raise ValueError("Invalid span list")
        protected = (
            any(tag(name)[0] == "profile" for name in acts)
            or any(slot in SENSITIVE for _, _, slot, _ in args)
            or any(map(private_span, spans))
            or bool(CONTACT.search(row["text"]))
        )
        unsafe = protected or (role == "user" and protect_next)
        protect_next = role == "agent" and protected
        if unsafe:
            counts["excluded_" + role + "_turns"] += 1
        key = None
        if role == "agent":
            requests = [(domain, slot) for domain, intent, slot, _ in args if intent == "request"]
            counts["request_arguments"] += len(requests)
            if len(requests) == 1:
                counts["one_request"] += 1
                domain, slot = requests[0]
                field = field_name(domain, slot)
                if field:
                    key = domain, field
                    counts["mapped_request"] += 1
                else:
                    counts["unmapped_request"] += 1
            elif requests:
                counts["multi_request"] += 1
            else:
                counts["no_request"] += 1
        turns.append(Turn(role, row["text"], args, row["metadata"], spans, key, unsafe))
    return tuple(turns)


def windows(turns, counts):
    for i, question in enumerate(turns):
        if not question.field:
            continue
        if i == 0 or i + 2 >= len(turns) or (
            turns[i - 1].role != "user" or turns[i + 1].role != "user" or turns[i + 2].role != "agent"
        ):
            counts["nonadjacent_singleton"] += 1
            continue
        first = turns[i - 1:i + 2]
        blocked = any(turn.unsafe for turn in first)
        if blocked:
            counts["private_singleton"] += 1
        else:
            h0, q1, u1 = (mask(turn.text) for turn in first)
            h1 = h0 + "\n" + u1
            yield Window("singleton", i, (Prompt(h0, q1), Prompt(h1, q1)))
        following = turns[i + 2]
        if not following.field:
            continue
        counts["adjacent_requests"] += 1
        if i + 4 >= len(turns) or turns[i + 3].role != "user" or turns[i + 4].role != "agent":
            counts["nonadjacent_quartet"] += 1
        elif question.field == following.field:
            counts["same_field"] += 1
        elif blocked or following.unsafe or turns[i + 3].unsafe:
            counts["private_quartet"] += 1
        else:
            h2 = h1 + "\n" + mask(turns[i + 3].text)
            q2 = mask(following.text)
            yield Window("quartet", i, (Prompt(h1, q1), Prompt(h1, q2), Prompt(h2, q1), Prompt(h2, q2)))


def survey(records, visitor=None, span_visitor=None):
    counts = Counter(dict.fromkeys((
        "dialogs", "agent", "user", "singleton", "quartet", "cells", "multi_request", "one_request",
        "mapped_request", "unmapped_request", "no_request", "nonadjacent_singleton", "private_singleton",
        "adjacent_requests", "nonadjacent_quartet", "same_field", "private_quartet", "singleton_calls",
        "quartet_calls", "same_role_neighbors",
    ), 0))
    schemas, index, prompts = set(), hashlib.sha256(), set()
    occurrences, callers, episodes = Counter(), defaultdict(set), Counter()
    normalized, request_fields = defaultdict(set), Counter()
    for call, dialog in enumerate(records):
        counts["dialogs"] += 1
        turns = read_turns(dialog, counts, schemas)
        request_fields.update(".".join(turn.field) for turn in turns if turn.field)
        if span_visitor is not None:
            for turn in turns:
                if not turn.unsafe:
                    span_visitor(turn)
        included = set()
        for win in windows(turns, counts):
            counts[win.kind] += 1
            included.add(win.kind)
            counts["cells"] += len(win.cells)
            episodes[call, win.start] += 1
            if win.kind == "quartet":
                episodes[call, win.start + 2] += 1
                if win.cells[0] == win.cells[1]:
                    counts["coincident_questions"] += 1
            index.update(canonical((call, win.start, [p.key() for p in win.cells])))
            for cell in win.cells:
                occurrences[cell] += 1
                callers[cell].add(call)
                projection = ([words(part) for part in cell.history.split("\n")], words(cell.request))
                normalized[digest(canonical(projection))].add(call)
                prompts.add(cell)
                prompts.add(cell.latest())
            if visitor is not None:
                visitor(call, turns, win)
        for kind in included:
            counts[kind + "_calls"] += 1
    if len(schemas) != 1:
        raise ValueError("No consistent turn schema")
    ordered = tuple(sorted(prompts, key=Prompt.key))
    return {
        "counts": dict(sorted(counts.items())), "act_schema": next(iter(schemas)),
        "mapped_requests_by_field": dict(sorted(request_fields.items())),
        "window_sha256": index.hexdigest(), "unique_inputs": len(ordered),
        "overlap": {
            "distinct_cells": len(occurrences), "extra_latest": len(ordered) - len(occurrences),
            "repeated_cells": sum(n > 1 for n in occurrences.values()),
            "excess_occurrences": counts["cells"] - len(occurrences),
            "cross_dialogue_cells": sum(len(group) > 1 for group in callers.values()),
            "distinct_casefolded_word_cells": len(normalized),
            "cross_dialogue_casefolded_word_cells": sum(len(group) > 1 for group in normalized.values()),
            "shared_request_episodes": sum(n > 1 for n in episodes.values()),
            "requests_in_multiple_quartets": sum(n > 2 for n in episodes.values()),
        },
    }, ordered
