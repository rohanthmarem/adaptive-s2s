from __future__ import annotations

from collections import Counter

from ..empty.analysis import distribution
from .plan import ORDER, STUDY
from .schedule import PACKET, PERIOD, RATE

ARMS = ("stock", "cadence")
KINDS = tuple(STUDY["each_partition"])
GATE = STUDY["gate"]


def sums(rows):
    counts = Counter()
    for row in rows:
        counts.update(row["counts"])
        counts["first_word_retained"] += row["positions"]["matched"] & 1
    return dict(counts)


def endpoints(rows):
    return [t for r in rows for t in r["endpoints"]]


def spans(row):
    return [(t["first"], t["stop"], t["last_voice"]) for t in row["endpoints"]]


def check_observations(rows, batches):
    if tuple((b["block"], b["arm"]) for b in batches) != ORDER:
        raise ValueError("Worker order changed")
    grouped = {arm: [] for arm in ARMS}
    for batch in batches:
        expected = [r for r in rows if r["block"] == batch["block"]]
        for ref, actual in zip(expected, batch["primary"], strict=True):
            if (
                any(ref[k] != actual[k] for k in ("id", "kind", "samples", "pcm"))
                or len(ref["words"]) != actual["counts"]["ref"]
                or any(len(actual[k]) * PACKET != ref["samples"] for k in ("callback", "blocking", "arrival"))
                or actual["calls"] != sum(t["fallback"] for t in actual["endpoints"])
                or actual["cache"] != 0 or actual["cpu"] <= 0
            ):
                raise ValueError("Wrong inputs, fallback routing or missing frames")
            grouped[batch["arm"]].append(actual)
    return grouped


def paired(a, b):
    differences = Counter()
    deltas = []
    for left, right in zip(a, b, strict=True):
        x, y = left["positions"], right["positions"]
        if left["id"] != right["id"] or any(x[k] != y[k] for k in ("short", "fillers")):
            raise ValueError("Unpaired reference")
        n = left["counts"]["ref"]
        first, last = 1, 1 << (n - 1)
        brief = (1 << n) - 1 if left["kind"] == "brief" else 0
        masks = {
            "all": (1 << n) - 1, "short": x["short"], "fillers": x["fillers"],
            "brief": brief, "first": first, "last": last, "protected": brief | x["short"] | last,
        }
        for key, mask in masks.items():
            differences[key + "_lost"] += (mask & x["matched"] & ~y["matched"]).bit_count()
            differences[key + "_recovered"] += (mask & y["matched"] & ~x["matched"]).bit_count()
        differences["edge_lost"] += (x["both"] & ~y["both"]).bit_count()
        differences["edge_recovered"] += (y["both"] & ~x["both"]).bit_count()
        differences["text_changed"] += left["text_sha256"] != right["text_sha256"]
        differences["timing_changed"] += left["timing_sha256"] != right["timing_sha256"]
        differences["vad_changed"] += left["silero"] != right["silero"]
        differences["spans_changed"] += spans(left) != spans(right)
        differences["new_empty_window"] += bool(left["counts"]["hyp"] and not right["counts"]["hyp"])
        differences["more_edits"] += right["counts"]["edits"] > left["counts"]["edits"]
        differences["fewer_edits"] += right["counts"]["edits"] < left["counts"]["edits"]
        if spans(left) == spans(right):
            for u, v in zip(left["endpoints"], right["endpoints"], strict=True):
                differences["new_empty_turn"] += bool(u["lexical"] and not v["lexical"])
                differences["endpoint_output_changed"] += u["output"] != v["output"]
                differences["partials_changed"] += u["partial_digest"] != v["partial_digest"]
                differences["fallback_changed"] += u["fallback"] != v["fallback"]
                differences["status_changed"] += u["trace"]["status"] != v["trace"]["status"]
                deltas.append(v["ms"]["endpoint"] - u["ms"]["endpoint"])
    return {
        "counts": dict(differences), "endpoint_delta_ms": distribution(deltas),
        "faster": sum(x < 0 for x in deltas), "slower": sum(x > 0 for x in deltas),
        "over_32ms_slower": sum(x > 32 for x in deltas),
    }


def phase(t):
    n = (t["stop"] - t["first"]) % PERIOD
    return min(n, PERIOD - n) <= PACKET


def summary(rows):
    turns = endpoints(rows)
    aborted = [t for row in rows for t in row["abandoned"]]
    attempts = turns + aborted
    counts = sums(rows)
    status = Counter(t["trace"]["status"] for t in turns)
    clocks = {
        k: distribution(t["ms"][k] for t in turns)
        for k in ("endpoint", "recognition", "last_voice", "queue", "drain")
    }
    clocks.update({
        k: distribution(1000 * t["trace"]["seconds"][k] for t in turns)
        for k in ("stop", "flush", "align", "slowest_push", "push", "begin")
    })
    clocks["last_word_to_final_return"] = distribution(
        r["endpoints"][-1]["ms"]["last_word"] for r in rows if r["endpoints"]
    )
    clocks.update({k: distribution(r[k] for r in rows) for k in ("cpu", "wall")})
    clocks.update({k: distribution(x for r in rows for x in r[k]) for k in ("callback", "arrival", "blocking")})
    return {
        "windows": len(rows), "endpoint_windows": sum(bool(r["endpoints"]) for r in rows),
        "split_windows": sum(len(r["endpoints"]) > 1 for r in rows), "abandoned": len(aborted),
        "unfinished_windows": sum(r["unfinished"] for r in rows),
        "endpoints": len(turns), "status": dict(status), "counts": counts,
        "wer": counts["edits"] / counts["ref"], "both_edges": counts["both"] / counts["ref"],
        "empty_turns": sum(not t["lexical"] for t in turns),
        "calls": sum(r["calls"] for r in rows), "fallback_repeats": sum(t["repeat"] for t in turns),
        "timeouts": status["timeout"], "frames": sum(len(r["callback"]) for r in rows),
        "ms": clocks, "threads": distribution(r["threads"] for r in rows),
        "peak_pending_samples": distribution(t["trace"]["peak_pending_samples"] for t in attempts),
        "input_s": sum(r["samples"] for r in rows) / RATE,
        "overruns": {k: sum(x > 32 for r in rows for x in r[k]) for k in ("callback", "arrival", "blocking")},
        "near_grid": sum(phase(t) for t in turns),
        "near_grid_ms": distribution(t["ms"]["endpoint"] for t in turns if phase(t)),
        "outside_grid_ms": distribution(t["ms"]["endpoint"] for t in turns if not phase(t)),
        "partials": sum(t["partials"] for t in attempts),
        "endpoint_pause_updates": sum(t["pause_updates"] for t in turns),
        "abandoned_partials": sum(t["partials"] for t in aborted),
        "abandoned_pause_updates": sum(t["pause_updates"] for t in aborted),
        "abandoned_samples": sum(t["trace"]["received"] - t["trace"]["consumed"] for t in aborted),
        "revisions": sum(t["revisions"] for t in attempts),
        "resumed_after_update": sum(t["resumed_after_update"] for t in attempts),
        "pause_resumes": sum(t["pause_resumes"] for t in attempts),
        "invalid": sum(r["invalid_words"] for r in rows) + counts["invalid_intervals"] + status["invalid"],
        "unretired": sum(not t["retired"] for t in turns) + sum(t["trace"]["draining"] for t in attempts),
        "corruption": sum(not t["ordered"] or not t["schedule_matches"] for t in attempts)
        + sum(not t["trace"]["received"] == t["trace"]["consumed"] == t["stop"] - t["first"] for t in turns),
        "errors": sum(bool(t["trace"]["error"] or t["native_errors"]) for t in attempts)
        + sum(t["final_updates"] != 1 for t in turns)
        + sum(status[k] for k in ("backend_failed", "decoder_error", "discontinuous", "mismatch", "bad_audio")),
    }


def gate(stock, cadence, changes, lengths):
    a, b = stock["ms"]["endpoint"], cadence["ms"]["endpoint"]
    opportunity = {
        "endpoints": min(stock["endpoints"], cadence["endpoints"]) >= GATE["min_natural_endpoints"],
        "lengths": all(
            v[arm]["endpoint_windows"] >= GATE["min_endpoint_windows_per_length"]
            for v in lengths.values() for arm in ARMS
        ),
        "pauses": cadence["endpoint_pause_updates"] >= GATE["min_actual_pause_refreshes"],
    }
    checks = {
        "p95_ratio": bool(a and b and b["p95"] <= GATE["primary_p95_max_ratio"] * a["p95"]),
        "p95_gain": bool(a and b and a["p95"] - b["p95"] >= GATE["primary_p95_min_improvement_ms"]),
        "p50": bool(a and b and b["p50"] <= GATE["primary_p50_max_ratio"] * a["p50"]),
        "process_cpu": cadence["process_cpu_ms"] <= GATE["max_aggregate_process_cpu_ratio"] * stock["process_cpu_ms"],
        "work_cpu": cadence["ms"]["cpu"]["total"] <= GATE["max_primary_work_cpu_ratio"] * stock["ms"]["cpu"]["total"],
        "edits": cadence["counts"]["edits"] <= stock["counts"]["edits"],
        "edits_by_length": all(v["cadence"]["counts"]["edits"] <= v["stock"]["counts"]["edits"] for v in lengths.values()),
        "tail": cadence["counts"]["trailing_missing"] <= stock["counts"]["trailing_missing"],
        "fallback": cadence["calls"] <= stock["calls"],
        "callback": cadence["overruns"]["callback"] <= stock["overruns"]["callback"],
        "timeouts": cadence["timeouts"] <= stock["timeouts"],
        "vad": not changes["vad_changed"] and not changes["spans_changed"],
        "empty": not changes.get("new_empty_turn", 0) and not changes["new_empty_window"],
        "words": not changes["protected_lost"],
        "partials": cadence["partials"] <= stock["partials"],
        **{k: not (stock[k] or cadence[k]) for k in ("errors", "corruption", "invalid", "unretired")},
    }
    decision = "inconclusive" if not all(opportunity.values()) else "advance" if all(checks.values()) else "reject"
    return {"decision": decision, "opportunity": opportunity, "checks": checks}


def compare(rows, batches, logs=None):
    grouped = check_observations(rows, batches)
    if logs is not None and tuple((r["block"], r["arm"]) for r in logs) != ORDER:
        raise ValueError("Unmatched process receipts")

    def subset(ids):
        filtered = {arm: [r for r in batch if r["id"] in ids] for arm, batch in grouped.items()}
        return {arm: summary(filtered[arm]) for arm in ARMS} | {"paired": paired(*filtered.values())}

    overall = subset({r["id"] for r in rows})
    lengths = {k: subset({r["id"] for r in rows if r["kind"] == k}) for k in KINDS}
    blocks = {k: subset({r["id"] for r in rows if r["block"] == i}) for i, k in enumerate(STUDY["partitions"])}
    for arm in ARMS:
        for key in ("process_cpu_ms", "process_wall_ms"):
            overall[arm][key] = sum(b[key] for b in batches if b["arm"] == arm)
        if logs is not None:
            for name in ("wall", "cpu"):
                key = "process_" + name + "_ms"
                overall[arm]["before_exit_" + key] = overall[arm][key]
                overall[arm][key] = 1000 * sum(r[name + "_s"] for r in logs if r["arm"] == arm)
    results = gate(overall["stock"], overall["cadence"], overall["paired"]["counts"], lengths)
    return results | {
        "all": overall, "length": lengths, "block": blocks, "promotion": False,
        "workers": [{k: v for k, v in b.items() if k != "primary"} for b in batches],
    }
