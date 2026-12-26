from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

from benchmark_reasoning import ROOT, describe_us, digest
from reasoning_records_sources import PROTOCOL, SPEC, collect, normalized

from inkling_duplex.policy import plan_reply
from inkling_duplex.policy_grounding_scope import scoped_lookup
from inkling_duplex.reasoning_records import Column, RecordBook, plan_records

SCHEMA = {
    "date": (("day",), ("when",)),
    "day": (("date",), ("when",)),
    "time": ((), ("when",)),
    "room": ((), ("where",)),
    "address": ((), ("where",)),
    "location": ((), ("where",)),
    "party": (("attendee",), ("who",)),
    "traffic_info": (("traffic",), ()),
}
PRIOR, LEXICAL, COLD, STATE = SPEC["arms"]
ARMS = (PRIOR, LEXICAL, COLD, STATE)


def make_book(session):
    if not session.rows or not session.labels:
        return None
    return RecordBook(
        [Column(k, *SCHEMA.get(k.lower(), ((), ())), suggest=k in ("event", "poi")) for k in session.labels],
        session.rows,
    )


@dataclass(frozen=True)
class Turn:
    role: str
    text: str


def history_start(session):
    lines = [" | ".join(session.labels), *(" | ".join(row) for row in session.rows)]
    return [Turn("user", "\n".join(lines))] if session.rows else []


def existing(text, history):
    return scoped_lookup(text, history) or plan_reply(text, history=[turn.text for turn in history])


class LexicalLookup:
    def __init__(self, book):
        self.fields = [
            set(normalized(" ".join((c.name, *c.aliases, *c.questions))).split()) for c in book.columns
        ]
        self.records = [set(normalized(" ".join(r)).split()) for r in book.rows]

    def lookup(self, text):
        terms = set(normalized(text).split())
        fields = [len(terms & v) for v in self.fields]
        matches = [len(terms & v) for v in self.records]
        strength = max(fields) * max(matches)
        return ((matches.index(max(matches)), fields.index(max(fields))),), strength


def cell_outcome(expected, proposed):
    if not proposed:
        return "deferred"
    if not expected:
        return "unscored_answer"
    if set(proposed) == set(expected):
        return "correct"
    if {r for r, c in proposed} != {r for r, c in expected}:
        return "other_row"
    return "partial" if set(proposed) < set(expected) else "other_field"


def outcome(q, plan):
    if not plan or plan.action == "answer":
        return cell_outcome(q.targets, plan.cells if plan else ())
    return plan.action


def old_outcome(q, plan, session):
    if not plan.direct_reply:
        return "deferred"
    if not q.targets:
        return "unscored_" + plan.action
    answer = " ".join(session.rows[i][j] for i, j in q.targets)
    if normalized(plan.direct_reply) == normalized(answer):
        return "exact_text"
    return "unknown" if plan.action == "unknown" else "other_direct"


@dataclass(frozen=True)
class Scored:
    group: str
    cluster: str
    session: str
    position: int
    form: str
    label: str
    arity: int
    results: dict[str, str]
    confidence: int


def measure(sessions):
    observations = []
    timing = defaultdict(list)
    schema_us = []
    rng = random.Random(51721)
    order = list(ARMS)
    for record in sessions:
        start = perf_counter_ns()
        book = make_book(record)
        schema_us.append(perf_counter_ns() - start)
        lexical = LexicalLookup(book) if book else None
        history = history_start(record)
        state = None
        for q in record.questions:
            rng.shuffle(order)
            results = {}
            confidence = 0
            next_state = None
            prior = None
            for arm in order:
                start = perf_counter_ns()
                if arm == PRIOR:
                    prior = existing(q.text, history)
                    timing[arm].append(perf_counter_ns() - start)
                    results[arm] = old_outcome(q, prior, record)
                elif arm == LEXICAL:
                    proposed, confidence = lexical.lookup(q.text) if lexical else ((), 0)
                    timing[arm].append(perf_counter_ns() - start)
                    results[arm] = cell_outcome(q.targets, proposed if confidence else ())
                else:
                    active = state if arm == STATE else None
                    plan = plan_records(q.text, book=book, state=active) if book is not None else None
                    timing[arm].append(perf_counter_ns() - start)
                    results[arm] = outcome(q, plan)
                    if arm == STATE and plan:
                        next_state = plan.state
            state = next_state
            history.append(Turn("user", q.text))
            if prior.direct_reply:
                history.append(Turn("assistant", prior.direct_reply))
            observations.append(
                Scored(
                    record.group,
                    record.cluster,
                    record.key,
                    q.position,
                    normalized(q.text),
                    q.label,
                    len(q.targets or ()),
                    results,
                    confidence,
                )
            )
    return observations, {k: describe_us(v) for k, v in timing.items()}, describe_us(schema_us)


def resample(pairs):
    if not pairs:
        return None
    rng = random.Random(SPEC["bootstrap"]["seed"])
    n = SPEC["bootstrap"]["replicates"]
    if all(b == 0 for a, b in pairs):
        return [0, 0]
    values = []
    for _ in range(n):
        sample = rng.choices(pairs, k=len(pairs))
        den, delta = map(sum, zip(*sample, strict=True))
        values.append(100 * delta / den)
    values.sort()
    return [round(values[i], 4) for i in (n // 40 - 1, n - 1 - n // 40)]


def compare(rows):
    clusters = defaultdict(Counter)
    info = Counter()
    for p in rows:
        old = p.results[COLD] == "correct"
        current = p.results[STATE] == "correct"
        info["gain"] += current and not old
        info["loss"] += old and not current
        clusters[p.cluster].update(n=1, change=int(current) - int(old))
    return {
        **info,
        "clusters": len(clusters),
        "bootstrap_delta_pp_95": resample([(v["n"], v["change"]) for v in clusters.values()]),
    }


def lexical_at_coverage(items, n):
    counts = defaultdict(Counter)
    for x in items:
        if x.confidence:
            counts[x.confidence].update(total=1, correct=x.results[LEXICAL] == "correct")
    expected = 0
    answered = 0
    for level in sorted(counts, reverse=True):
        c = counts[level]
        take = min(n - answered, c["total"])
        expected += take * c["correct"] / c["total"]
        answered += take
    return {"answered": answered, "expected_correct_random_ties": round(expected, 4)}


def counts(items):
    result = {"n": len(items)}
    for name in ARMS:
        c = Counter(v.results[name] for v in items)
        if name != PRIOR:
            answered = sum(c[k] for k in ("correct", "other_row", "other_field", "partial"))
            c["answers"] = answered
        result[name] = c
    result["lexical_at_stateful_count"] = lexical_at_coverage(items, result[STATE]["answers"])
    return result


def group_report(items, seen):
    eligible = [p for p in items if p.arity]
    followups = [p for p in eligible if p.position > 0]
    unscored = [p for p in items if not p.arity]
    return {
        "all_turns": len(items),
        "sessions": len({r.session for r in items}),
        "selection": Counter(p.label for p in items),
        "eligible": counts(eligible),
        "single_cell": counts([p for p in eligible if p.arity == 1]),
        "followups": counts(followups),
        "new_wording": counts([p for p in eligible if p.form not in seen]),
        "state_vs_cold": compare(eligible),
        "unscored": {k: Counter(p.results[k] for p in unscored) for k in ARMS},
    }


def source():
    paths = [Path(__file__), Path(__file__).with_name("reasoning_records_sources.py")]
    for name in (
        "policy",
        "policy_grounding_scope",
        "policy_grounding",
        "policy_grounding_live",
        "reasoning_records",
    ):
        paths.append(ROOT / "src/inkling_duplex" / (name + ".py"))
    return {p.name: digest(p) for p in paths}


def benchmark(phase):
    obs, timing, build = measure(collect(phase))
    forms = set()
    if phase == "test":
        forms = {normalized(t.text) for r in collect("development") for t in r.questions}
    groups = {
        g: group_report([p for p in obs if p.group == g], forms) for g in sorted({v.group for v in obs})
    }
    if phase == "test":
        if any(groups[g]["sessions"] != n for g, n in SPEC["collections"]["kvret"]["test"].items()):
            raise ValueError("Incomplete KVRET release")
        expected = SPEC["collections"]["sqa"]["test_counts"]
        valid = (
            groups["sqa"]["all_turns"],
            groups["sqa"]["sessions"],
            len({p.cluster for p in obs if p.group == "sqa"}),
        )
        if valid != (expected["questions"], expected["sequences"], expected["tables"]):
            raise ValueError(f"SQA count mismatch {valid}")
    return {
        "phase": phase,
        "protocol": digest(PROTOCOL),
        "source": source(),
        "timing_us": timing,
        "book_preparation_us": build,
        "groups": groups,
        "issues": [
            [p.session, p.position, p.results[STATE]]
            for p in obs
            if p.results[STATE] in ("other_row", "other_field", "partial", "unscored_answer")
        ],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true", required=True)
    p.add_argument("--phase", choices=("development", "test"), required=True)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = benchmark(args.phase)
    if args.output:
        args.output.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    for name, data in result["groups"].items():
        print(name, data["eligible"][STATE], data["state_vs_cold"], data["unscored"][STATE])
    print(result["timing_us"], result["book_preparation_us"])


if __name__ == "__main__":
    main()
