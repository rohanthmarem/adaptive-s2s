import base64
import hashlib
import re
import struct
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import islice

from reasoning_gap_data import (
    CLOCK,
    EXPERIMENT,
    ROOT,
    checked,
    fingerprint,
    require,
)
from reasoning_gap_external_data import (
    AUDIT,
    BENCH,
    LOCK,
    committed,
    inventory,
    rows,
)
from reasoning_gap_external_score import Trace, livekit_reference, unpack
from reasoning_gap_external_store import read
from reasoning_gap_trigger import FIRST, stream, track

CACHE = ROOT / "out/reasoning/gap_fusion"
PLAN = EXPERIMENT / "gap_fusion_plan.json"
PREDICTIONS = EXPERIMENT / "gap_fusion_predictions.json"
RESULT = EXPERIMENT / "gap_fusion_results.json"
GENERAL = BENCH["expected_cohorts"]["general"]
FOLDS = tuple(range(5))
TRANSFER = 5


@dataclass(frozen=True, slots=True)
class Evidence:
    p: float
    count: int
    span: int
    gamma18: int
    gamma19: int


@dataclass(frozen=True, slots=True)
class Example:
    key: str
    duration: int
    pcm: str
    prefix: str | None
    features: tuple[Evidence, ...]
    limits: tuple[int, ...]
    trace: Trace
    calls: int

    def schedule(self, waits):
        return tuple(
            check + (action - FIRST) * CLOCK
            for check, action, limit in zip(
                self.trace.shared, waits, self.limits, strict=True
            )
            if action <= limit
        )


def fire(probabilities, example, waits):
    actions = iter(waits)
    released = tuple(t * CLOCK for t in stream(probabilities, lambda _: next(actions)))
    require(
        next(actions, None) is None and released == example.schedule(waits),
        "Deadline replay differs",
    )
    return released


def decode(clip, gate, smart, verify_waits=None):
    trace = unpack(gate, smart, clip.us)
    raw = base64.b64decode(gate["vad"], validate=True)
    probabilities = struct.unpack(f"<{gate['packets']}f", raw)
    events, limits, active = track(probabilities)
    require(
        [e.stop for e in events] == gate["stops"] and list(limits) == gate["limits"],
        "Cached candidate clocks differ",
    )
    index = active.find(b"\1")
    prefix = None
    if index >= 0 and index + 16 <= len(active):
        prefix = hashlib.sha256(raw[4 * index : 4 * (index + 16)]).hexdigest()
    features = tuple(
        Evidence(p, e.count, e.stop - e.start, g18, g19)
        for e, p, g18, g19 in zip(
            events,
            trace.probability,
            trace.waits["gamma_18"],
            trace.waits["gamma_19"],
            strict=True,
        )
    )
    require(
        all(0 <= e.p <= 1 and 4 <= e.count <= e.span for e in features),
        "Invalid trigger",
    )
    row = Example(
        clip.key,
        clip.us,
        clip.sha256,
        prefix,
        features,
        limits,
        trace,
        sum(c[1] * CLOCK <= clip.us for c in smart["smart_calls"]),
    )
    if verify_waits is not None:
        fire(probabilities, row, verify_waits)
    return row


def examples(replay=None):
    plan = committed(PLAN)
    checked(LOCK, plan["prior_prediction_sha256"])
    checked(AUDIT, plan["prior_input_sha256"])
    committed(AUDIT)
    prior = committed(LOCK)
    clips = inventory()
    data, hashes = {}, {}
    for clip in clips:
        gate, smart = (read(k, clip, prior["pipeline_hash"]) for k in ("gate", "smart"))
        require(smart["parent"] == gate["hash"], "Mismatched trace")
        hashes[clip.key] = [gate["hash"], smart["hash"]]
        waits = replay[clip.key] if replay is not None else None
        data[clip.key] = decode(clip, gate["trace"], smart["trace"], waits)
    require(
        fingerprint(hashes) == prior["trace_manifest_sha256"],
        "Changed prediction cache",
    )
    return clips, data


@dataclass(frozen=True, slots=True)
class Origin:
    cohort: str
    first: str
    second: str | None
    words: tuple[str, ...]
    context: frozenset


def tokens(text):
    return tuple(re.findall(r"[a-z0-9]+", text.lower()))


def origin(row):
    name, cohort = row["id"], row["cohort"]
    if cohort == "general":
        match = re.fullmatch(r"en__(\d+)_(\d+)__user_turn_\d+", name)
    elif cohort == "short_turns":
        match = re.fullmatch(r"short-v4-validation-(\d+)-p(\d+)", name)
    else:
        match = re.fullmatch(r"accented-v4-validation-(\d+)", name)
    require(match and cohort in BENCH["expected_cohorts"], "Unknown recording ID")
    words = tokens(" ".join(w["word"] for w in row["words"]))
    context = frozenset(
        tokens(m["content"]) for m in row["messages"] if m["role"] == "assistant"
    ) - {()}
    return Origin(
        cohort, match[1], match[2] if len(match.groups()) == 2 else None, words, context
    )


def origins(clips):
    utterances = [c for c in clips if c.source == "livekit"]
    metadata = rows(["id", "cohort", "words.list.element.word", "messages"])
    table = {c.key: origin(row) for c, row in zip(utterances, metadata, strict=True)}
    require(
        Counter(r.cohort for r in table.values()) == BENCH["expected_cohorts"]
        and all(
            (r.cohort == "general") == (i < GENERAL)
            for i, r in enumerate(table.values())
        ),
        "Cohort ordering changed",
    )
    return table


def training_references(clips, table):
    inputs = [c for c in clips if c.source == "livekit" and c.index < GENERAL]
    labels = islice(
        rows(["id", "language", "duration", "cohort", "silence_spans"]), GENERAL
    )
    result = {}
    for clip, row in zip(inputs, labels, strict=True):
        item = table[clip.key]
        require(
            item.cohort == row["cohort"] == "general"
            and row["id"].startswith(f"en__{item.first}_{item.second}__"),
            "Outside general enrollment",
        )
        result[clip.key] = livekit_reference(clip, row)
    require(len(result) == GENERAL, "Incomplete training cohort")
    return result


def components(table, data):
    neighbors = defaultdict(list)
    for key, src in table.items():
        example = data[key]
        neighbors["pcm", example.pcm].append(key)
        if example.prefix:
            neighbors["prefix", example.prefix].append(key)
        neighbors["source", src.first].append(key)
        if src.second:
            neighbors[
                "source" if src.cohort == "general" else "part", src.second
            ].append(key)
    parent = {key: key for key in table}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for group in neighbors.values():
        for key in group[1:]:
            a, b = root(group[0]), root(key)
            parent[max(a, b)] = min(a, b)
    return {key: root(key) for key in table}


def balanced_folds(groups):
    counts = Counter(groups.values())
    require(len(counts) >= len(FOLDS), "Too few independent groups")
    sizes = [0] * len(FOLDS)
    folds = {}
    for group, count in sorted(counts.items(), key=lambda i: (-i[1], i[0])):
        index = min(FOLDS, key=sizes.__getitem__)
        folds[group] = index
        sizes[index] += count
    return {k: folds[g] for k, g in groups.items()}


def phrases(words):
    return {words[i : i + 5] for i in range(len(words) - 4)}


def exclusion_flags(general, transfer, data, groups):
    heads = {r.first for r in general.values()}
    tails = {r.second for r in general.values()}
    texts = {r.words for r in general.values() if r.words}
    contexts = {t for r in general.values() for t in r.context}
    grams = {p for w in texts for p in phrases(w)}
    pcm = {data[k].pcm for k in general}
    prefixes = {data[k].prefix for k in general} - {None}
    flags = {}
    for key, source in transfer.items():
        identifiers = {source.first, source.second} - {None}
        matches = {
            "first_id": identifiers & heads,
            "second_id": identifiers & tails,
            "empty_text": not source.words,
            "same_text": source.words in texts,
            "five_words": grams & phrases(source.words),
            "same_assistant_message": source.context & contexts,
            "same_pcm": data[key].pcm in pcm,
            "same_active_prefix": data[key].prefix in prefixes,
        }
        flags[key] = sorted(name for name, flag in matches.items() if flag)
    excluded = {groups[k] for k, v in flags.items() if v}
    for key in transfer:
        if not flags[key] and groups[key] in excluded:
            flags[key].append("connected_variant")
    return flags


def split(table, data):
    general = {k: v for k, v in table.items() if v.cohort == "general"}
    transfer = {k: v for k, v in table.items() if v.cohort != "general"}
    train_groups = components(general, data)
    test_groups = components(transfer, data)
    excluded = exclusion_flags(general, transfer, data, test_groups)
    parts = balanced_folds(train_groups)
    result = {}
    for key in data:
        if key in general:
            result[key] = [parts[key], train_groups[key], "general", []]
        elif key in transfer:
            result[key] = [
                TRANSFER,
                test_groups[key],
                transfer[key].cohort,
                excluded[key],
            ]
        else:
            require(key.startswith("fdb-"), "Unknown transfer row")
            result[key] = [TRANSFER, key, "fdb", []]
    return result


def population(assignment):
    general = [v for v in assignment.values() if v[0] != TRANSFER]
    transfer = [v for v in assignment.values() if v[2] in ("accented", "short_turns")]
    counts = Counter(v[1] for v in general)
    return {
        "general_groups": len(counts),
        "largest_general_group": max(counts.values()),
        "fold_sizes": [sum(v[0] == fold for v in general) for fold in FOLDS],
        "transfer": dict(Counter(v[2] for v in transfer)),
        "transfer_groups": len({v[1] for v in transfer}),
        "primary": dict(Counter(v[2] for v in transfer if not v[3])),
        "primary_groups": len({v[1] for v in transfer if not v[3]}),
        "excluded_any": sum(bool(v[3]) for v in transfer),
        "exclusion_rows_nonexclusive": dict(
            Counter(reason for v in transfer for reason in v[3])
        ),
    }
