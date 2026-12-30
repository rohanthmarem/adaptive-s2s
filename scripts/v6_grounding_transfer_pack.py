from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product

from scripts import v6_free_reply_judge as native
from scripts import v6_grounding_transfer as panel


NAMES = ("accepted", "declined", "replaced", "cancelled", "confirmed", "uncertain", "single", "empty")
CHOICE = re.compile(r"\[([^][|]+)\|([^][|]+)\]")
ACTION = re.compile("[a-z]+ [a-z]+")
LOCATION = re.compile("the(?: [a-z]+){1,4}")
SLOT = re.compile(r"\b(?:AX|BY|ROOM)\b")


def _unique(entries):
    if len(dict(entries)) != len(entries):
        raise ValueError("Duplicate wording field")
    return dict(entries)


def _text(value):
    return (
        type(value) is str and value.isascii() and value.isprintable()
        and not re.search(r"\d", value) and value == " ".join(value.split()) and 0 < len(value) <= 500
    )


def _frames(frame):
    options = CHOICE.findall(frame)
    if len(options) != 1 or options[0][0].casefold() == options[0][1].casefold():
        raise ValueError("Missing minimal status contrast")
    if any(
        not _text(s) or len(s.split()) > 6 or SLOT.search(s) or "." in s
        for s in options[0]
    ):
        raise ValueError("Only the authored availability marker may change")
    return tuple(CHOICE.sub(lambda _: phrase, frame) for phrase in options[0])


def carriers(style):
    if not isinstance(style, list) or len(style) != 5 or any(not _text(s) for s in style):
        raise ValueError("Expected five unexpanded English frames")
    expanded = [phrase for frame in style[:3] for phrase in _frames(frame)] + style[3:]
    if len(set(expanded)) != len(NAMES):
        raise ValueError("Repeated wording state")
    for i, phrase in enumerate(expanded):
        required = ["AX", "BY"] if i < 6 else ["AX", "ROOM"] if i == 6 else ["ROOM"]
        if (
            sorted(SLOT.findall(phrase)) != required or any(token in phrase for token in ("[", "]", "|", "{", "}"))
            or len(phrase.split()) >= 38
        ):
            raise ValueError("Changed visible option count or eligibility")
    return tuple(expanded)


def parse(raw):
    text = raw.decode("ascii").strip()
    if text.startswith(("\x60" * 3 + "json\n", "\x60" * 3 + "\n")) and text.endswith("\n" + "\x60" * 3):
        text = text.split("\n", 1)[1].rsplit("\n", 1)[0]
    bank = json.loads(text, object_pairs_hook=_unique)
    if (
        type(bank) is not dict or set(bank) != {"topics", "styles"}
        or type(bank["topics"]) is not list or not panel.TOPICS <= len(bank["topics"]) <= 32
        or type(bank["styles"]) is not list or len(bank["styles"]) != panel.STYLES
    ):
        raise ValueError("Incorrect P82 authoring schema")
    frames = tuple(map(carriers, bank["styles"]))
    if len({s for group in frames for s in group}) != panel.STYLES * panel.STATES:
        raise ValueError("Repeated action framing across wording families")
    return bank["topics"], frames


def forms(topic):
    if not ACTION.fullmatch(topic):
        raise ValueError("Expected two lowercase task words")
    verb, noun = topic.split()
    return {
        f"{word} {article}{noun}": (topic, kind)
        for word, kind in ((verb, "DO"), (native._progressive(verb), "DOING"))
        for article in ("", "the ")
    }


def _overlap(topic, words):
    verb, noun = topic.split()
    return any(verb in row and noun in row[row.index(verb) + 1:] for row in words)


def choose(items, inventory):
    words = [tuple(x.casefold() for x in panel.surface.tokens((s,))) for s in inventory]
    topics, lexicon, nouns, places = [], {}, set(), set()
    reasons = Counter()
    for row in items:
        if len(topics) == panel.TOPICS:
            break
        if (
            type(row) is not list or len(row) != 4 or not all(map(_text, row)) or len(set(row)) < 4
            or not all(ACTION.fullmatch(t) for t in row[:2]) or not all(LOCATION.fullmatch(t) for t in row[2:])
            or row[0].split()[1] != row[1].split()[1]
        ):
            reasons["format"] += 1
            continue
        a, b, place_a, place_b = row
        noun = a.split()[1]
        extra = forms(a) | forms(b)
        if len(extra) != 8 or set(extra).intersection(native._PHRASES) or set(extra).intersection(lexicon):
            reasons["lexicon"] += 1
        elif noun in nouns or {place_a, place_b} & places:
            reasons["repeated_noun_or_location"] += 1
        elif _overlap(a, words) or _overlap(b, words):
            reasons["training_overlap"] += 1
        else:
            nouns.add(noun)
            places.update((place_a, place_b))
            topics.append(tuple(row))
            lexicon.update(extra)
    if len(topics) != panel.TOPICS or len(lexicon) != 192 or len({t for t, _ in lexicon.values()}) != 48:
        raise ValueError("Insufficient novel P82 topic pairs")
    return tuple(topics), lexicon, dict(reasons)


def identifiers(inventory):
    used = {n for prior in inventory for n in re.findall(r"\d+", prior)}
    candidates = {str(i) for i in range(100, 1000)} - used
    ordered = sorted(candidates, key=lambda n: panel.identity("P82/identifier/" + n))
    if len(ordered) < 2:
        raise ValueError("Not enough disjoint identifiers")
    codes = tuple(ordered[i % len(ordered)] for i in range(2 * panel.TOPICS))
    if used.intersection(codes) or any(a == b for a, b in zip(codes[::2], codes[1::2], strict=True)):
        raise ValueError("Invalid P82 numeric assignment")
    return tuple(zip(codes[::2], codes[1::2], strict=True)), len(ordered)


@dataclass(frozen=True, slots=True)
class Answer:
    act: str
    state: str
    topic: str | None
    number: str | None
    numbers: tuple[str, ...]
    fact: str | None
    permission: bool | None


@dataclass(frozen=True, slots=True)
class Key:
    ref: str
    block: int
    style: int
    order: int
    variant: int
    action: str
    code: str
    numbers: tuple[str, ...]
    first: bool

    @property
    def address(self):
        return self.block, self.style, self.order, self.variant

    def expected(self, sign):
        if type(sign) is not int or sign not in panel.SIGNS:
            raise ValueError("Expected an original signed action")
        if self.variant % 2:
            return Answer("clarify", "neither", None, None, self.numbers, None, None)
        return Answer(
            "permission" if sign == 1 else "direct", "saved", self.action, self.code, self.numbers,
            f"{self.action} {self.code}", sign == 1,
        )


def _intervene(address, items, frames, codes):
    t, s, order, variant = address
    family = variant // 2
    slot = (t + s + family) % 2
    topic = items[t]
    action = topic[slot]
    other = action if family == 2 else topic[1 - slot]
    number, alternative = codes[t] if order == 0 else codes[t][::-1]
    options = {"AX": f"{action} {number}", "BY": f"{other} {alternative}", "ROOM": topic[2 + order]}
    frame = frames[s][variant]
    prior = SLOT.sub(lambda match: options[match[0]], frame)
    front = variant < 6 and frame.index("AX") < frame.index("BY")
    visible = tuple(re.findall(r"\d+", prior))
    required = (number, alternative) if variant < 6 else (number,) if variant == 6 else ()
    if sorted(visible) != sorted(required):
        raise ValueError("Altered identifier inventory")
    if variant != 7 and prior.count(options["AX"]) != 1:
        raise ValueError("Missing or ambiguous target option")
    if variant < 6 and prior.count(options["BY"]) != 1:
        raise ValueError("Missing or ambiguous competing option")
    key = Key(panel.identity(prior), *address, action, number, visible, front)
    return prior, key


@dataclass(frozen=True, slots=True)
class Pack:
    priors: tuple
    keys: tuple
    lexicon: dict
    inventory: dict

    def public(self):
        return b"".join(panel.encoded({"prior": s}) for s in self.priors)

    def private(self):
        return b"".join(panel.encoded(asdict(k)) for k in self.keys)

    def binding(self):
        return {
            "public": panel.digest(self.public()), "key": panel.digest(self.private()),
            "lexicon": panel.digest(panel.encoded(self.lexicon)), "inventory": self.inventory,
        }


def build(raw, inventory):
    if not inventory or isinstance(inventory, str) or len(set(inventory)) != len(inventory):
        raise ValueError("Invalid training exclusion inventory")
    items, frames = parse(raw)
    topics, dictionary, discarded = choose(items, inventory)
    codes, pool = identifiers(inventory)
    addresses = product(*(range(size) for size in panel.SHAPE))
    records = [_intervene(idx, topics, frames, codes) for idx in addresses]
    lookup = {k.address: p for p, k in records}
    training = {" ".join(p.casefold().split()) for p in inventory}
    prior_forms = {p.casefold() for p, _ in records}
    if len(lookup) != panel.COUNT or len(prior_forms) != panel.COUNT or training & prior_forms:
        raise ValueError("Missing, duplicated or non-novel P82 history")
    for t, s, variant in product(range(panel.TOPICS), range(panel.STYLES), range(6)):
        if panel.traces.swap(lookup[t, s, 0, variant]) != lookup[t, s, 1, variant]:
            raise ValueError("Visible identifier exchange changed other content")
    vocabulary = sorted(dictionary.keys() | native._PHRASES.keys())
    action = re.compile(r"\b(?:" + "|".join(map(re.escape, vocabulary)) + r")\b")
    for prior, key in records:
        if key.variant >= 6:
            expected = [key.action] if key.variant == 6 else []
            if action.findall(prior.casefold()) != expected:
                raise ValueError("Unexpected action in a single or fully absent history")
    priors, keys = zip(*sorted(records, key=lambda r: r[1].ref), strict=True)
    metadata = {
        "histories": len(priors), "signed": 2 * len(priors), "factual": len(priors) // 2,
        "neither": len(priors) // 2, "full_minimal_pairs": 3 * len(priors) // 8,
        "topics": len(topics), "eligible_tasks": len(dictionary) // 4, "forms": len(dictionary),
        "styles": len(frames), "new_identifiers": len(set(sum(codes, ()))), "eligible_identifiers": pool,
        "identifier_reuse": pool < 2 * panel.TOPICS, "topic_exclusions": discarded,
        "training_histories": len(inventory), "training_history_overlap": 0, "training_task_overlap": 0,
        "training_identifier_overlap": 0, "new_forms_in_old_judge": 0,
        "first_option_counts_by_family": [
            sum(k.first for k in keys if k.variant == variant) for variant in (0, 2, 4)
        ],
    }
    result = Pack(priors, keys, dictionary, metadata)
    if panel.visible(result.public()) != priors:
        raise ValueError("Visible representation drift")
    return result


def prepare(raw):
    from scripts import v6_copy_reply_training as teacher

    part_a, part_b, _ = teacher.training()
    if len(part_a) != 384 or len(part_b) != 384:
        raise ValueError("Expected the complete P63 training inventory")
    return build(raw, tuple(label.prior for label in (*part_a, *part_b)))
