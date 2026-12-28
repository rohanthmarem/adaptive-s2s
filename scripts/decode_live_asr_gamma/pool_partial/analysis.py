from __future__ import annotations

import math
from collections import Counter

from .evidence import require

GRAPHS = ("frontend", "encoder", "adapter", "cross_kv", "decoder_kv")
PACKET = 512


def stats(values):
    x = sorted(values)
    if not x:
        return None
    require(all(math.isfinite(v) for v in x), "Non-finite measurement")

    def q(f):
        index = f * (len(x) - 1)
        a, b = math.floor(index), math.ceil(index)
        return round(x[a] + (x[b] - x[a]) * (index - a), 6)

    return {"n": len(x), "min": x[0], "p50": q(0.5), "p95": q(0.95), "max": x[-1], "sum": round(math.fsum(x), 6)}


def groups(data):
    wheel, native, shared = (data[k] for k in ("wheel", "native", "shared"))
    ids = [r["id"] for r in wheel]
    first = {r["id"] for r in native}
    require(
        len(ids) == len(set(ids)) == 36 and len(first) == len(native) == 18
        and [r["id"] for r in shared] == ids and [i for i in ids if i in first] == [r["id"] for r in native],
        "Missing or reordered windows",
    )
    result = {"wheel": wheel, "shared": shared, "native_A": native}
    for name, rows in (("wheel", wheel), ("shared", shared)):
        for label in ("A", "B"):
            result[name + "_" + label] = [r for r in rows if (r["id"] in first) == (label == "A")]
    return result


def graph_cost(items):
    require(all(len(u["events"]) <= 1 for u in items), "Nested stage measurements")
    events = [u["events"][0] if u["events"] else {} for u in items]
    require(all(not e or set(e) == set(GRAPHS) for e in events), "Missing stage")
    stages = {}
    for name in GRAPHS:
        records = [event.get(name, {}) for event in events]
        stages[name] = {
            "calls": sum(record.get("calls", 0) for record in records),
            "errors": sum(record.get("failures", 0) for record in records),
            **{k + "_ms": stats(r.get(k, 0) / 1e6 for r in records) for k in ("wall", "cpu", "peak_wall")},
        }
    return {
        "updates": len(items), "no_graph_work": events.count({}), "stages": stages,
        **{k + "_ms": stats(sum(r[k] for r in event.values()) / 1e6 for event in events) for k in ("wall", "cpu")},
    }


def endpoint_components(turns):
    rows = []
    for t in turns:
        phases = [e for u in t["updates"] if u["stopping"] for e in u["events"]]
        parts = {k: sum(e[k]["wall"] for e in phases) / 1e6 for k in GRAPHS}
        parts["other_flush"] = t["trace"]["seconds"]["flush"] * 1000 - sum(parts.values())
        parts["align"] = t["trace"]["seconds"]["align"] * 1000
        parts["queue"] = t["ms"]["queue"]
        parts["remaining"] = t["ms"]["endpoint"] - sum(parts.values())
        rows.append(parts | {"endpoint": t["ms"]["endpoint"]})
    rows.sort(key=lambda p: p["endpoint"])
    result = {}
    for key, q in (("p50", 0.5), ("p95", 0.95)):
        x = (len(rows) - 1) * q
        a, b = rows[math.floor(x)], rows[math.ceil(x)]
        result[key] = {k: round(a[k] + (b[k] - a[k]) * (x - int(x)), 6) for k in a}
    return result


def summary(rows, metered):
    turns = [t for r in rows for t in r["endpoints"]]
    abandoned = [t for r in rows for t in r["abandoned"]]
    all_captures = turns + abandoned
    updates = [u for c in all_captures for u in c["updates"]]
    counts = Counter()
    for row in rows:
        counts.update(row["counts"])
        require(
            all(PACKET * len(row[k]) == row["samples"] for k in ("arrival", "blocking", "callback"))
            and row["counts"]["edits"] == sum(row["counts"][k] for k in ("substitutions", "deletions", "insertions"))
            and row["calls"] == sum(t["fallback"] for t in row["endpoints"]),
            "Incomplete row accounting",
        )
        for turn in row["endpoints"]:
            i = turn["stop"] // PACKET - 1
            ms = turn["ms"]
            require(
                math.isclose(ms["queue"], row["arrival"][i], abs_tol=1e-6)
                and math.isclose(ms["endpoint"], ms["queue"] + row["callback"][i] + ms["recognition"], abs_tol=1e-6),
                "Shifted endpoint origin",
            )
    clocks = {k: stats(t["ms"][k] for t in turns) for k in ("endpoint", "last_voice", "recognition", "queue", "drain")}
    for key in ("flush", "align", "push", "slowest_push", "stop"):
        clocks[key] = stats(t["trace"]["seconds"][key] * 1000 for t in turns)
    clocks.update({key: stats(row[key] for row in rows) for key in ("cpu", "wall")})
    costs = {}
    if metered:
        costs = {
            phase: graph_cost([u for u in updates if u["stopping"] == (phase == "stop")])
            for phase in ("stop", "partial")
        }
    return {
        "windows": len(rows), "endpoints": len(turns), "frames": sum(len(row["arrival"]) for row in rows),
        "counts": dict(counts), "wer": counts["edits"] / counts["ref"], "ms": clocks,
        "threads": stats(r["threads"] for r in rows),
        "thread_histogram": dict(Counter(str(r["threads"]) for r in rows)),
        "status": dict(Counter(t["trace"]["status"] for t in turns)),
        "abandoned": dict(Counter(t["trace"]["status"] for t in abandoned)),
        "unconsumed_abandoned_samples": sum(t["trace"]["received"] - t["trace"]["consumed"] for t in abandoned),
        "draining": sum(t["trace"]["draining"] for t in all_captures),
        "unretired": sum(not t["retired"] for t in turns),
        "fallback": sum(t["fallback"] for t in turns), "repeats": sum(t["repeat"] for t in turns),
        "invalid_words": sum(row["invalid_words"] for row in rows),
        "bad_captures": sum(
            not t["complete_trace"] or not t["ordered"] or not t["schedule_matches"]
            or bool(t["trace"]["error"] or t["native_errors"]) for t in all_captures
        ),
        "incomplete_audio": sum(
            not t["trace"]["received"] == t["trace"]["consumed"] == t["stop"] - t["first"] for t in turns
        ),
        "pending_samples": stats(t["trace"]["peak_pending_samples"] for t in all_captures),
        "blocked_over_32ms": {
            key: sum(v > 32 for r in rows for v in r[key]) for key in ("arrival", "callback", "blocking")
        },
        "updates": len(updates), "revisions": sum(t["revisions"] for t in all_captures),
        "components_at_endpoint_quantiles_ms": endpoint_components(turns) if metered and turns else None,
        "stages_per_update": costs,
    }


def capture_signature(c):
    return (
        tuple(c.get(k) for k in ("output", "capture_first", "first", "stop", "last_voice", "partial_digest",
                                 "ordered", "complete_trace", "retired", "fallback", "repeat")),
        tuple(c["trace"][k] for k in ("received", "consumed", "status", "draining")),
        [{k: v for k, v in u.items() if k != "events"} for u in c["updates"]],
    )


def work(c):
    return [[{k: v["calls"] for k, v in e.items()} for e in u["events"]] for u in c["updates"]]


def update_key(u):
    return tuple(sorted((k, v) for k, v in u.items() if k != "events"))


def span(row):
    return [(t["first"], t["stop"], t["last_voice"]) for t in row["endpoints"]]


def compare(left, right, metered=False):
    differences, observed, ms, cpu = Counter(), Counter(), [], []
    for a, b in zip(left, right, strict=True):
        require(all(a[k] == b[k] for k in ("id", "pcm", "kind", "samples")), "Unpaired audio")
        cpu.append(b["cpu"] - a["cpu"])
        for key in ("text_sha256", "timing_sha256", "silero", "counts", "positions", "calls", "cache", "unfinished"):
            differences[key] += a[key] != b[key]
        for key in ("endpoints", "abandoned"):
            differences[key] += list(map(capture_signature, a[key])) != list(map(capture_signature, b[key]))
            if metered:
                differences["stage_call_counts"] += list(map(work, a[key])) != list(map(work, b[key]))
            if len(a[key]) == len(b[key]):
                for x, y in zip(a[key], b[key], strict=True):
                    observed[key] += 1
                    differences[key + "_capture_output"] += x.get("output") != y.get("output")
                    differences[key + "_partial"] += x.get("partial_digest") != y.get("partial_digest")
                    differences[key + "_pass_count"] += len(x["updates"]) != len(y["updates"])
                    for u, v in zip(x["updates"], y["updates"]):
                        observed["passes"] += 1
                        differences["pass_signature"] += update_key(u) != update_key(v)
                        differences["pass_output"] += u["output"] != v["output"]
        for position in ("matched", "both"):
            old, new = a["positions"][position], b["positions"][position]
            differences[position + "_lost"] += (old & ~new).bit_count()
            differences[position + "_gained"] += (new & ~old).bit_count()
        if span(a) == span(b):
            ms.extend(y["ms"]["endpoint"] - x["ms"]["endpoint"]
                      for x, y in zip(a["endpoints"], b["endpoints"], strict=True))
        else:
            differences["unmatched_spans"] += 1
    return {
        "pairs": len(cpu), "matched_counts": dict(observed), "disagreement": dict(differences),
        "paired_endpoint_ms": stats(ms), "paired_window_cpu_ms": stats(cpu),
        "faster": sum(v < 0 for v in ms), "slower": sum(v > 0 for v in ms),
        "over_32ms_slower": sum(v > 32 for v in ms),
    }


def aggregate(data):
    rows = groups(data)
    summaries = {name: summary(batch, not name.startswith("wheel")) for name, batch in rows.items()}
    pairs = {}
    for a, b in (
        ("wheel", "shared"), ("wheel_A", "shared_A"), ("wheel_B", "shared_B"),
        ("wheel_A", "native_A"), ("native_A", "shared_A"),
    ):
        key = a + "_to_" + b
        pairs[key] = compare(rows[a], rows[b], metered=a == "native_A")
        pairs[key]["delta_ms"] = {
            f"{k}_{q}": round(summaries[b]["ms"][k][q] - summaries[a]["ms"][k][q], 6)
            for k, q in (("endpoint", "p50"), ("endpoint", "p95"), ("endpoint", "max"), ("cpu", "sum"))
        }
    return {"summaries": summaries, "pairs": pairs}
