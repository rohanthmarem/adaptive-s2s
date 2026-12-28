from __future__ import annotations

from ..empty.analysis import distribution
from .plan import GRAPHS


def span(start, stop, a, b):
    return max(0, min(stop, b) - max(start, a))


def pending(turn):
    origin, due, began, entry, returned, drained = turn["clock_ns"]
    if (
        not origin < due <= began <= entry <= returned <= drained
        or due - origin != turn["stop"] * 10**9 // 16000
        or any(turn["ms"][k] != value / 1e6 for k, value in {
            "endpoint": returned - due, "queue": began - due, "recognition": returned - entry,
            "drain": drained - returned,
        }.items())
    ):
        raise ValueError("Changed scheduled endpoint clocks")
    prior = origin
    for _, start, stop, a, b, _ in turn["operations"]:
        if not prior <= start <= stop or b < a:
            raise ValueError("Overlapping serialized operations")
        prior = stop
    pushes = [op for op in turn["operations"] if op[0] == "push"]
    flushes = [op for op in turn["operations"] if op[0] == "flush"]
    submitted = [s for s in turn["submissions"] if s[-1]]
    pushed = sum(p[-1] for p in pushes)
    if pushed != turn["trace"]["consumed"] or sum(s[1] for s in submitted) != turn["trace"]["received"]:
        raise ValueError("Missing submission or push")
    pending_at_entry = sum(n for _, n, _, stop, _ in submitted if stop <= entry) - sum(
        p[-1] for p in pushes if p[2] <= entry
    )
    if pending_at_entry < 0:
        raise ValueError("Negative recognized backlog")
    start_flush = flushes[0][1] if flushes else returned
    overlap = sum(span(entry, returned, p[1], p[2]) for p in pushes)
    old = sum(span(entry, returned, p[1], p[2]) for p in pushes if p[1] < entry)
    partial = sum(span(entry, returned, *u["ns"][:2]) for u in turn["updates"] if not u["stopping"])
    return {
        "pending_samples": pending_at_entry,
        "callback_ms": (entry - began) / 1e6, "before_flush_ms": (start_flush - entry) / 1e6,
        "push_during_recognition_ms": overlap / 1e6, "already_running_push_ms": old / 1e6,
        "partial_during_recognition_ms": partial / 1e6,
        "endpoint_ms": (returned - due) / 1e6, "queue_ms": (began - due) / 1e6,
        "after_flush_start_ms": (returned - start_flush) / 1e6,
    }


def signature(rows):
    return [
        [[event[0] for event in u["events"]] for u in c["updates"]]
        for row in rows for c in row["endpoints"] + row["abandoned"]
    ]


def graph_summary(items):
    graph = {}
    for i, name in enumerate(GRAPHS):
        calls = [[event for event in update["events"] if event[0] == i] for update in items]
        graph[name] = {
            "calls": sum(map(len, calls)), "updates_with_work": sum(bool(c) for c in calls),
            "slowest_call_ms": max(((e[2] - e[1]) / 1e6 for group in calls for e in group), default=0),
            **{key: distribution(sum(e[a + 1] - e[a] for e in group) / 1e6 for group in calls)
               for key, a in (("wall_ms", 1), ("cpu_ms", 3))},
        }
    return graph


def timeline(rows, native):
    turns = [c for row in rows for c in row["endpoints"]]
    attempts = [c for row in rows for c in row["endpoints"] + row["abandoned"]]
    samples = [pending(t) for t in turns]
    pending_summary = {k: distribution(p[k] for p in samples) for k in samples[0]} if samples else {}
    updates = [u for c in attempts for u in c["updates"]]
    result = {
        "updates": len(updates), "at_entry": pending_summary,
        "overlapping_partial": sum(p["partial_during_recognition_ms"] > 0 for p in samples),
        "pending_push": sum(p["pending_samples"] > 0 for p in samples),
        "push_ms": distribution(
            (op[2] - op[1]) / 1e6 for c in attempts for op in c["operations"] if op[0] == "push"
        ),
    }
    for key in ("partial", "stop"):
        items = [u for u in updates if u["stopping"] == (key == "stop")]
        result[key] = {
            "updates": len(items), "graph_ms_per_update": graph_summary(items) if native else None,
            "wall_ms": distribution((u["ns"][1] - u["ns"][0]) / 1e6 for u in items),
            "cpu_ms": distribution((u["ns"][3] - u["ns"][2]) / 1e6 for u in items),
        }
    return result
