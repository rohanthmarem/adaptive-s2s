from __future__ import annotations

import hashlib
import json
import math
import resource
import sys
from collections import Counter
from statistics import mean, median
from time import perf_counter_ns

from inkling_duplex.phrases import speakable
from scripts.utterance_boundary.controls import SYSTEMS
from scripts.utterance_boundary.replay import CHUNKS, Schedule, chunks, observe

CAPS = (0, 4)
MEMORY_LIMIT = 90


def memory():
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    value = raw / (2**20 if sys.platform == "darwin" else 1024)
    if value > MEMORY_LIMIT:
        raise MemoryError("Stop before the 100 MiB limit")
    return round(value, 2)


def stats(values):
    x = sorted(values)
    if not x:
        return None
    return {key: round(value, 4) for key, value in (
        ("min", x[0]), ("median", median(x)), ("p95", x[math.ceil(.95 * len(x)) - 1]),
        ("max", x[-1]), ("mean", mean(x)),
    )}


def delta(candidate, current):
    values = [a - b for a, b in zip(candidate, current, strict=True)]
    return {"earlier": sum(x < 0 for x in values), "later": sum(x > 0 for x in values),
            "same": values.count(0), "distribution": stats(values)}


def clock(runs):
    return {"confirm": stats(r.first for r in runs), "render": stats(r.render for r in runs),
            "first_words": stats(r.first_words for r in runs),
            "previews": sum(r.previewed for r in runs), "hits": sum(r.reused for r in runs),
            "reusable_first": sum(r.render < r.first for r in runs),
            "multiple_phrases": sum(len(r.cuts) > 1 for r in runs)}


def movement(a, b):
    return {k: delta([getattr(v, k) for v in a], [getattr(v, k) for v in b]) for k in ("first", "render")}


def digest_trial(proof, case, cap, mode, name, run):
    proof.update((repr((case.key, cap, mode, name, run)) + "\n").encode())


def latency(records):
    result = {}
    proof = hashlib.sha256()
    for cap in CAPS:
        data = {name: [] for name in SYSTEMS}
        for case, schedule in records:
            for name, factory in SYSTEMS.items():
                run = observe(factory, case, schedule, cap)
                digest_trial(proof, case, cap, "measured", name, run)
                data[name].append(run)
        result[str(cap)] = {}
        for suite in ("pooled", *sorted({r.family for r, _ in records})):
            ix = [i for i, (q, _) in enumerate(records) if suite in ("pooled", q.family)]
            by_arm = {k: [v[i] for i in ix] for k, v in data.items()}
            a, b = by_arm["candidate"], by_arm["current"]
            result[str(cap)][suite] = {
                "n": len(ix), "distinct_replies": len({speakable(records[i][0].text) for i in ix}),
                "protected_rows": sum(bool(records[i][0].spans) for i in ix),
                "landmark_rows": sum(bool(records[i][0].deadlines) for i in ix),
                "first_token": stats(records[i][1].at[0] for i in ix),
                "eos": stats(records[i][1].eos for i in ix),
                "arms": {k: clock(v) | {
                    "before_eos": sum(r.first < records[i][1].eos for i, r in zip(ix, v, strict=True)),
                    "stream_violations": sum(bool(r.violations) for r in v),
                    "past_cap_bound": sum(r.cap_delay for r in v),
                    "missed_landmark": sum(r.timely < len(records[i][0].deadlines)
                                           for i, r in zip(ix, v, strict=True)),
                    "stream_cut": sum(bool(r.unsafe) for r in v),
                    "legacy_renderer_cut": sum(bool(r.legacy.unsafe) for r in v),
                    "shared_renderer_cut": sum(bool(r.shared.unsafe) for r in v),
                    "renderer_token_loss": sum(r.shared.token_loss for r in v),
                    "renderer_text_changed": sum(r.shared.changed for r in v),
                    "existing_kokoro_calls": sum(r.legacy.calls for r in v),
                    "guarded_kokoro_calls": sum(r.shared.calls for r in v),
                } for k, v in by_arm.items()},
                "candidate_minus_current": movement(a, b),
                "changed_segmentations": sum(x.cuts != y.cuts for x, y in zip(a, b, strict=True)),
            }
    return {"units": "milliseconds_from_original_decode_request", "runs": result, "audit": proof.hexdigest()}


def flags(case, cap, run):
    return {
        "stream_cut": bool(run.unsafe),
        "legacy_renderer_cut": bool(run.legacy.unsafe),
        "shared_renderer_cut": bool(run.shared.unsafe),
        "inside_preview": bool(run.unsafe_preview),
        "canceled_preview": run.previewed > run.reused,
        "later_than_landmark": bool(case.deadlines and not run.early),
        "missed_landmark": run.timely < len(case.deadlines),
        "cap_extended": bool(cap and run.first_words > cap),
        "cap_overdue": run.cap_delay,
        "stream_violations": bool(run.violations),
        "legacy_text_changed": run.legacy.changed,
        "shared_text_changed": run.shared.changed,
        "legacy_token_loss": run.legacy.token_loss,
        "shared_token_loss": run.shared.token_loss,
    }


def any_chunk(rows, outcomes, cap):
    failures = {}
    totals = Counter()
    for i, row in enumerate(rows):
        across = [outcomes[mode][i] for mode in CHUNKS]
        combined = Counter()
        for run in across:
            combined.update(flags(row, cap, run))
        combined["varies_by_chunk"] = len({r.cuts for r in across}) > 1
        failures[row.key] = {k for k, v in combined.items() if v}
        totals.update({k: int(v > 0) for k, v in combined.items()})
    return dict(totals), failures


def transitions(rows, failures, left, right):
    a, field_a = left
    b, field_b = right
    states = Counter((field_a in failures[a][r.key], field_b in failures[b][r.key]) for r in rows)
    return {"fixed": states[False, True], "introduced": states[True, False],
            "both_bad": states[True, True], "both_good": states[False, False]}


def audit_line(case, cap, mode, name, run):
    failures = [k for k, v in flags(case, cap, run).items() if v]
    if failures:
        print(json.dumps({"key": case.key, "cap": cap, "delivery": mode, "system": name, "flags": failures,
                          "stream_offsets": run.unsafe, "legacy_offsets": run.legacy.unsafe,
                          "guarded_offsets": run.shared.unsafe, "preview_offsets": run.unsafe_preview,
                          "violations": run.violations}))


def matrix(rows, cap, audit=None):
    observations = {k: {mode: [] for mode in CHUNKS} for k in SYSTEMS}
    proof = hashlib.sha256()
    for case in rows:
        for mode in CHUNKS:
            schedule = Schedule.steps(chunks(case.text, mode))
            for name, factory in SYSTEMS.items():
                run = observe(factory, case, schedule, cap)
                digest_trial(proof, case, cap, mode, name, run)
                observations[name][mode].append(run)
                if name == audit:
                    audit_line(case, cap, mode, name, run)
        memory()
    totals, failures, clocks = {}, {}, {}
    for arm, across in observations.items():
        totals[arm], failures[arm] = any_chunk(rows, across, cap)
        clocks[arm] = clock(across["pieces"])
    candidate = observations["candidate"]
    reference = observations["current"]
    movement_by_mode = {}
    for mode in CHUNKS:
        a, b = candidate[mode], reference[mode]
        clean = [i for i, r in enumerate(b) if not r.legacy.unsafe]
        movement_by_mode[mode] = {"all": movement(a, b), "current_safe_n": len(clean),
                                  "current_safe": movement([a[i] for i in clean], [b[i] for i in clean])}
    families = {}
    for family in sorted({r.family for r in rows}):
        group = [r for r in rows if r.family == family]
        families[family] = {
            "n": len(group), "spans": sum(bool(r.spans) for r in group),
            "landmarks": sum(bool(r.deadlines) for r in group),
            "stream": transitions(group, failures, ("candidate", "stream_cut"), ("current", "stream_cut")),
            "renderer": transitions(group, failures, ("candidate", "shared_renderer_cut"),
                                    ("current", "legacy_renderer_cut")),
        }
    return {
        "n": len(rows), "protected_rows": sum(bool(r.spans) for r in rows),
        "protected_spans": sum(len(r.spans) for r in rows),
        "landmark_rows": sum(bool(r.deadlines) for r in rows), "landmarks": sum(len(r.deadlines) for r in rows),
        "risk_any_chunking": totals, "matched_by_family": families,
        "piece_steps": clocks, "candidate_minus_current_steps": movement_by_mode,
        "audit": proof.hexdigest(),
    }


def overhead(records):
    arms = tuple(SYSTEMS)
    results = {}
    for cap in CAPS:
        measured = {a: [] for a in arms}
        for repeat in range(len(arms) + 1):
            for i, (_, schedule) in enumerate(records):
                offset = (repeat + i) % len(arms)
                for name in arms[offset:] + arms[:offset]:
                    begin = perf_counter_ns()
                    stream = SYSTEMS[name](first_max_words=cap)
                    for piece in schedule.pieces:
                        if piece:
                            stream.feed(piece)
                            stream.preview()
                    stream.flush()
                    elapsed = (perf_counter_ns() - begin) / 1000
                    if repeat:
                        measured[name].append(elapsed)
        results[str(cap)] = {"us_per_complete_stream": {k: stats(v) for k, v in measured.items()},
                             "observations_per_arm": len(measured["current"])}
    return results
