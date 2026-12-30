import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product

import numpy as np

from scripts import v6_scope_data as original
from scripts import v6_scope_router_data as fresh
from scripts import v6_scope_router_tables as packets
from scripts import v6_scope_router_witness as witness
from scripts import v6_topic_binding as binder


TAGS = (*original.CUES, None)
FACTORS = tuple(product(range(2), repeat=5))
REJECT = "not the {}"
MENTION = "the {} was just an example"
TRAIN_NAMES = ("neru", "pavik")
NAMES = {
    "p48": (
        ("vomu", "zeptin"), ("bavir", "kelpo"), ("lernu", "osket"), ("pifal", "gremu"),
        ("tavik", "zemba"), ("fedin", "wolek"), ("dovil", "mepra"), ("radom", "jivul"),
    ),
    "fresh": (
        ("pemli", "kusav"), ("zulmo", "bexin"), ("fevik", "rompa"), ("dekin", "nimro"),
        ("jolta", "suvan"), ("hibro", "zelik"), ("vasko", "gelun"), ("mivre", "cavor"),
    ),
}


@dataclass(frozen=True, slots=True)
class Row:
    prior: tuple[str, ...]
    request: str
    code: int
    unsort: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Frame:
    prior: tuple[str, ...]
    carrier: str
    nouns: tuple[str, str]
    aliases: tuple[str, str]


def stamp(items):
    digest = hashlib.sha256()
    for item in items:
        digest.update(json.dumps(item, separators=(",", ":"), allow_nan=False).encode() + b"\n")
    return digest.hexdigest()


def align(prompts, table):
    text, tokens = {}, {}

    def register(kind, plain, encoded):
        if (
            text.setdefault((kind, plain), encoded) != encoded
            or tokens.setdefault((kind, encoded), plain) != plain
        ):
            raise ValueError("P53 text and token identities are not bijective")

    result = []
    for prompt, (slots, query, code) in zip(prompts, packets.raw_rows(table), strict=True):
        tag, words = binder.request(prompt)
        if (
            prompt[0] != ("system", original.SYSTEM) or prompt[2] != ("assistant", "Okay.")
            or code != TAGS.index(tag)
        ):
            raise ValueError("Unbound P53 context or cue")
        prior = witness.sentences(prompt[1][1])
        register("request", words, query)
        ordered = sorted(slots)
        for sentence, slot in zip(prior, slots, strict=True):
            register("prior", sentence, slot)
        result.append(Row(prior, words, code, tuple(ordered.index(s) for s in slots)))
    return result


def twins(requests):
    if len(requests) != 2:
        raise ValueError("Expected two requests")
    left, right = sorted(requests)
    diff = [(a, b) for a, b in zip(left.split(), right.split(), strict=True) if a != b]
    if len(diff) != 1 or any(not re.fullmatch("[a-z]+", w) for w in diff[0]):
        raise ValueError("Expected a single different noun")
    a, b = diff[0]
    carrier = " ".join("{}" if w == a else w for w in left.split())
    if carrier.count("{}") != 1 or (carrier.format(a), carrier.format(b)) != (left, right):
        raise ValueError("Ambiguous topic substitution")
    return carrier, (a, b)


def families(rows, cues):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row.prior][row.request].append(row.code)
    result = {}
    for prior, requests in groups.items():
        if any(sorted(codes) != list(range(cues)) for codes in requests.values()):
            raise ValueError("Missing or repeated cue twin")
        result[prior] = twins(requests)
    return result


def collapse(rows, values):
    families(rows, 3)
    width = len(rows[0].prior)
    if (
        values.dtype != np.float32 or values.shape != (3, len(rows), width)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid P53 sentence values")
    paired = defaultdict(list)
    for row, matrix in zip(rows, values.transpose(1, 0, 2), strict=True):
        if sorted(row.unsort) != list(range(width)):
            raise ValueError("Invalid P53 sentence permutation")
        paired[row.prior, row.code].append(matrix[:, row.unsort].tobytes())
    result = {}
    digest = hashlib.sha256()
    for key, copies in sorted(paired.items()):
        if len(copies) != 2 or len(set(copies)) != 1:
            raise ValueError("P53 value bytes differ between the two request topics")
        raw, = set(copies)
        result[key] = np.frombuffer(raw, np.float32).reshape(3, width)
        digest.update(raw)
    return result, {
        "history_cue_twins": len(result), "equal_seed_slot_pairs": len(result) * 3 * width,
        "ordered_bytes_sha256": digest.hexdigest(),
    }


def declaration(aliases, nouns, assignment, order):
    return " ".join(
        f"{aliases[i]} means {nouns[i ^ assignment]}." for i in (order, 1 - order)
    )


def contrast(positive, negative, role, first):
    distractor = (REJECT, MENTION)[role].format(negative)
    clauses = (positive, distractor)
    return f"{clauses[first]} — {clauses[1 - first]}"


def compose(frame, role, first, order, assignment, focus):
    gloss = declaration(frame.aliases, frame.nouns, assignment, order)
    active = frame.carrier.format(frame.aliases[focus])
    query = contrast(active, frame.aliases[1 - focus], role, first)
    return f"{gloss} {query}"


def requests(frame):
    result = tuple(compose(frame, *factors) for factors in FACTORS)
    if len(set(result)) != len(FACTORS):
        raise ValueError("Repeated composed address problem")
    for i in (0, 16):
        bag = Counter(binder.WORD.findall(result[i].lower()))
        if any(Counter(binder.WORD.findall(q.lower())) != bag for q in result[i:i + 16]):
            raise ValueError("Word multiset changed under the contrast")
    return result


def _assert_aliases(rows):
    names = [*TRAIN_NAMES, *(name for pairs in NAMES.values() for pair in pairs for name in pair)]
    if len(names) != len(set(names)):
        raise ValueError("Repeated alias across splits")
    vocabulary = {w for r in rows for s in (*r.prior, r.request) for w in binder.WORD.findall(s.lower())}
    if vocabulary.intersection(names):
        raise ValueError("Alias collides with a sentence or carrier")


def training(table):
    examples = original.train()
    rows = align((e.messages for e in examples), table)
    _assert_aliases(rows)
    pairs = families(rows, 2)
    labels = [e.key.permission for e in examples]
    if labels != table["target"].tolist():
        raise ValueError("Unbound training actions")
    control = table["shuffled"].tolist()
    selected, audit = witness.audit([(r.prior, r.request, r.code) for r in rows], labels, control)
    ids, _ = witness.audit(list(packets.raw_rows(table)), labels, control)
    addresses = {}
    for row, target, index in zip(rows, selected, ids, strict=True):
        prior = tuple(sorted(row.prior))
        if row.unsort[row.prior.index(prior[target])] != index:
            raise ValueError("Text and encoded training witnesses disagree")
        key = prior, row.request
        if addresses.setdefault(key, (target, pairs[row.prior])) != (target, pairs[row.prior]):
            raise ValueError("Training address changed with cue or order")
    records = []
    for (prior, request), (target, (carrier, nouns)) in sorted(addresses.items()):
        topic, = (i for i, noun in enumerate(nouns) if request == carrier.format(noun))
        bits = int(stamp([prior, request])[:2], 16)
        assignment = bits & 1
        gloss = declaration(TRAIN_NAMES, nouns, assignment, (bits >> 1) & 1)
        other = nouns[1 - topic]
        for query in (
            request, gloss + " " + carrier.format(TRAIN_NAMES[topic ^ assignment]),
            contrast(request, other, 0, (bits >> 2) & 1),
            contrast(request, other, 1, (bits >> 3) & 1),
        ):
            records.append((prior, query, target))
    if len(addresses) != 1280 or len(records) != 5120 or len({r[:2] for r in records}) != len(records):
        raise ValueError("Incomplete training exposure")
    return records, {"witness": audit, "examples": len(records), "sha256": stamp(records)}


def held(panel, table, values):
    prompts = {"p48": original.blind, "fresh": fresh.blind}[panel]()
    rows = align(prompts, table)
    _assert_aliases(rows)
    pairs = families(rows, 3)
    bank, audit = collapse(rows, values)
    names = dict(zip(sorted({nouns for _, nouns in pairs.values()}), NAMES[panel], strict=True))
    frames = tuple(Frame(prior, carrier, nouns, names[nouns]) for prior, (carrier, nouns) in sorted(pairs.items()))
    frozen = np.stack([[bank[f.prior, cue] for cue in range(3)] for f in frames])
    if len(frames) != 160 or len(bank) != 480 or len(names) != 8:
        raise ValueError("Incomplete held history coverage")
    fingerprint = stamp((f.prior, requests(f)) for f in frames)
    return frames, frozen, audit | {
        "histories": len(frames), "addresses": len(frames) * len(FACTORS),
        "cells": len(frames) * len(FACTORS) * 3, "prompts": fingerprint,
    }
