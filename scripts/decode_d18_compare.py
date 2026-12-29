from __future__ import annotations

from collections import Counter
from math import ceil
from statistics import median

from scripts import decode_d18_shadow as shadow
from scripts.decode_d18_pilot_guard import require
from scripts.decode_d18_shadow_contract import Arm, Credit, Pair

PARITY = ("reference", "partials", "updates", "projection", "status", "fallback", "abstention")
WINDOW = ("id", "kind", "site", "block", "reference", "packets", "abandoned", "unfinished")
ZERO = ("abstain", "revoked", "changed", "unfinished", "no_observer", "fallback")


def statistics(values):
    values = sorted(values)
    require(all(shadow.finite(v) and v >= 0 for v in values), "measurement")
    if not values:
        return {"n": 0, "p50": None, "p95": None, "max": None}
    return {"n": len(values), "p50": median(values), "p95": values[ceil(0.95 * len(values)) - 1],
            "max": values[-1]}


def arm(row):
    first = row["turns"][0] if row["turns"] else {}
    return Arm(first.get("due", 0), first.get("asr", 0), len(row["turns"]), bool(row["abandoned"]),
               row["unfinished"], first.get("fallback", False))


def validate(row, tap):
    require(row["packets"] == len(row["arrival"]) == len(row["blocking"]) and not row["drops"], "dropped")
    require(sum(t["submitted"] for t in row["turns"]) <= int(tap), "dispatches")
    for i, t in enumerate(row["turns"]):
        due, returned = t["due"], t["asr"]
        require(shadow.finite(due, returned) and 0 <= due <= returned, "asr_clock")
        if t["ready"] is not None:
            require(shadow.finite(t["ready"]) and t["ready"] >= returned, "projection_clock")
        require((t["projection"] is None) == (t["ready"] is None), "projection_proof")
        require(t["submitted"] in (0, 1) and t["reason"] in (*ZERO, "late", "match"), "observer_state")
        if not tap or i:
            require(t["reason"] == "no_observer" and t["trigger"] is t["candidate"] is None
                    and not t["submitted"], "unexpected_observer")
        if t["trigger"] is not None:
            require(shadow.finite(t["trigger"], t["flush_enter"])
                    and due <= t["trigger"] <= t["flush_enter"], "trigger_clock")
            require(t["flush_enter"] <= returned or t["fallback"], "flush_clock")
        if t["submitted"]:
            require(shadow.finite(t["trigger"], t["candidate"])
                    and t["candidate"] >= t["trigger"], "candidate_clock")
        elif t["candidate"] is not None:
            require(False, "unexpected_result")
        if t["reason"] in ("late", "match"):
            require(t["submitted"] == 1 and t["ready"] is not None, "missing_proof")


def pair(stock, tap):
    validate(stock, False)
    validate(tap, True)
    require(all(stock[k] == tap[k] for k in WINDOW) and len(stock["turns"]) == len(tap["turns"]), "window_parity")
    for a, b in zip(stock["turns"], tap["turns"], strict=True):
        require(all(a[k] == b[k] for k in PARITY), "reference_parity")
    first = tap["turns"][0] if tap["turns"] else {}
    comparison = Pair(arm(stock), arm(tap), first.get("flush_enter", 0))
    gate = shadow.arm_gate(comparison)
    if gate:
        return Credit(gate)
    reason = first["reason"]
    if reason in ZERO:
        return Credit(reason)
    return shadow._matched_overlap(comparison, first["trigger"], first["candidate"])


def summarize(rows):
    turns = [t for r in rows for t in r["turns"]]
    blocking = [v for r in rows for v in r["blocking"]]
    arrival = [v for r in rows for v in r["arrival"]]
    ready = [t["ready"] - t["due"] for t in turns if t["ready"] is not None]
    return {
        "windows": len(rows), "events": len(turns), "packets": len(arrival),
        "missing_windows": sum(not r["turns"] for r in rows),
        "split_windows": sum(len(r["turns"]) > 1 for r in rows),
        "abandoned_turns": sum(r["abandoned"] for r in rows),
        "unfinished_windows": sum(r["unfinished"] for r in rows),
        "fallback": sum(t["fallback"] for t in turns), "statuses": dict(Counter(t["status"] for t in turns)),
        "partial_updates": sum(t["updates"][0] for t in turns),
        "final_updates": sum(t["updates"][1] for t in turns),
        "dispatches": sum(t["submitted"] for t in turns),
        "observer_outcomes": dict(Counter(t["reason"] for t in turns)),
        "invalid_authority": dict(Counter(t["abstention"] for t in turns if t["abstention"])),
        "abstentions": dict(Counter(t["skip"] for t in turns if t.get("skip"))),
        "worker_cpu_ms": sum(r["cpu_ms"] for r in rows),
        "paced_wall_ms": sum(r["wall_ms"] for r in rows),
        "dropped": sum(r["drops"] for r in rows),
        "blocking_ms": statistics(blocking), "arrival_lag_ms": statistics(arrival),
        "over_32ms": sum(ms > 32 for ms in blocking), "arrival_over_32ms": sum(ms > 32 for ms in arrival),
        "input_ready_ms": statistics(ready), "asr_ms": statistics(t["asr"] - t["due"] for t in turns),
        "phases_ms": {key: statistics(t["ms"][key] for t in turns if t["ms"].get(key) is not None)
                      for key in ("flush", "align", "drain", "queue", "projection", "recognition", "settle")},
        "trigger_after_due_ms": statistics(t["trigger"] - t["due"] for t in turns if t["trigger"] is not None),
        "candidate_ms": statistics(t["candidate"] - t["trigger"] for t in turns if t["candidate"] is not None),
    }


def group(pairs):
    credits = [pair(a, b) for a, b in pairs]
    return {
        "windows": len(pairs), "reasons": dict(Counter(c.reason for c in credits)),
        "raw_ms": statistics(c.raw_ms for c in credits), "capped_ms": statistics(c.capped_ms for c in credits),
        "zero_cost_upper_ms": statistics(c.upper_ms for c in credits),
        "arms": {key: summarize([p[i] for p in pairs]) for i, key in enumerate(("stock", "tap"))},
    }


def aggregate(panel, pairs, cpu):
    primary = panel.summarize([(a["id"], pair(a, b)) for a, b in pairs])
    report = group(pairs)
    stock, tap = (report["arms"][k] for k in ("stock", "tap"))
    require(shadow.finite(cpu["stock"], cpu["tap"]) and min(cpu.values()) > 0, "process_cpu")
    ratio = cpu["tap"] / cpu["stock"]
    delta = None
    if stock["input_ready_ms"]["n"]:
        delta = tap["input_ready_ms"]["p95"] - stock["input_ready_ms"]["p95"]
    return report | {
        "primary": primary, "process_cpu_s": cpu, "cpu_ratio": ratio, "ready_p95_delta_ms": delta,
        "parity_checked": ["full_pcm", "endpoint", "partials", "update_counts", "final_words", "projection"],
        "strata": {
            key: {v: group([p for p in pairs if p[0][key] == v]) for v in sorted({p[0][key] for p in pairs})}
            for key in ("block", "kind", "site")
        },
        "consider_followup": primary["credit_reaches_50ms"] and ratio <= 1.1 and delta is not None
        and delta <= 0 and tap["dropped"] <= stock["dropped"],
        "promotion": False,
    }
