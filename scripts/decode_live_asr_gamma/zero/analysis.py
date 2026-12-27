from __future__ import annotations

import math
from collections import Counter

from ..empty.analysis import distribution
from .plan import ORDER, SPEC

GROUPS = ("zero", "lsb", "quiet", "word")
MODES = ("isolated", "continuous")
ARMS = ("stock", "zero")
ACCEPTABLE = {"ok", "empty", "invalid", "no_path", "unsupported"}


def evidence(rows, batches):
    observed = {}
    for (block, arm), batch in zip(ORDER, batches, strict=True):
        targets = [r for r in rows if r["block"] == block]
        ids = [(r["id"], r["kind"]) for r in targets]
        if batch["block"] != block or batch["arm"] != arm or len(targets) != 24:
            raise ValueError("Broken worker balance")
        for records in [batch["primary"], *(batch["admission"][mode] for mode in MODES)]:
            if [(r["id"], r["kind"]) for r in records] != ids:
                raise ValueError("Changed observations or order")
        statuses = Counter([batch["startup"]["warmup"], *(r["trace"]["status"] for r in batch["primary"])])
        if statuses != batch["adapter_counts_through_primary"]:
            raise ValueError("Unaccounted adapter decisions")
        for row, target in zip(batch["primary"], targets, strict=True):
            if (
                row["samples"] != target["samples"] or not row["threads"] > 0
                or any(not math.isfinite(n) or n < 0 for n in row["ms"].values())
                or row["ms"]["wall"] < row["samples"] / 16 or row["ms"]["cpu"] <= 0
                or row["calls"] != row["word_calls"] or not 0 <= row["repeat_transcriptions"] <= row["calls"]
                or (row["edits"] is not None) != (row["kind"] == "word")
            ):
                raise ValueError("Invalid PCM or clocks")
        observed[block, arm] = batch
    return observed


def equal_nonzero(a, b):
    return (
        a["kind"] != "zero" and a["trace"]["status"] == b["trace"]["status"]
        and all(a[k] == b[k] for k in ("id", "output", "samples", "calls", "word_calls", "repeat_transcriptions"))
        and a["blocked"] == b["blocked"] == 0
    )


def clean(row, arm):
    trace = row["trace"]
    if trace["draining"] or trace["error"] or not row["retired"] or trace["received"] != row["samples"]:
        return False
    if arm == "zero" and row["kind"] == "zero":
        return (
            row["blocked"] == 1 and trace["status"] == "cancelled"
            and not row["output"]["text"] and not row["output"]["words"]
            and not row["calls"] and not row["word_calls"] and not row["repeat_transcriptions"]
        )
    return (
        trace["status"] in ACCEPTABLE and row["calls"] == int(trace["status"] != "ok")
        and trace["consumed"] == row["samples"] and row["blocked"] == 0
    )


def checks(stock, guarded):
    for data, gate in ((stock, False), (guarded, True)):
        clear = data["cancel"]
        if (
            clear["status"] != "cancelled" or not clear["declined"] or clear["draining"]
            or clear["error"] or clear["retirements"] != 1 or set(data["prefetch"]) != set(GROUPS)
        ):
            return False
        for kind, result in data["prefetch"].items():
            blocked = gate and kind == "zero"
            if (
                result["accepted"] != (not blocked) or result["pending"] or result["draining"] or result["error"]
                or result["status"] != "cancelled" or result["guard_retired"] != blocked
                or not result["repeat_equal"]
                or any(result[k] != int(not blocked) for k in ("hits", "calls", "cache"))
                or (blocked and (result["output"]["text"] or result["output"]["words"]))
            ):
                return False
        for key, kind in (("zero_to_signal", "lsb"), ("signal_to_zero", "zero")):
            result = data[key]
            if (
                result["accepted"] != (not gate or key == "signal_to_zero")
                or result["pending"] or result["hits"] or result["calls"] != (1 if gate else 2)
                or result["output"] != data["prefetch"][kind]["output"]
            ):
                return False
    return (
        guarded["in_flight"] == {"detached": True, "empty": True, "fresh": True, "hits": 0, "cache": 0}
        and all(stock["prefetch"][k]["output"] == guarded["prefetch"][k]["output"] for k in GROUPS if k != "zero")
    )


def admission_summary(records):
    return {
        "clips": len(records), "clips_opened": sum(bool(r["opens"]) for r in records),
        "peak_probability": distribution(r["peak_probability"] for r in records),
        **{key: sum(r[key] for r in records) for key in (
            "opens", "endpoints", "exact_zero_endpoints", "cross_boundary_endpoints", "carried",
        )},
    }


def summary(rows):
    words = [r["edits"] for r in rows if r["edits"] is not None]
    return {
        "n": len(rows), "samples": sum(r["samples"] for r in rows),
        "received": sum(r["trace"]["received"] for r in rows),
        "consumed": sum(r["trace"]["consumed"] for r in rows),
        "status": dict(Counter(r["trace"]["status"] for r in rows)),
        "errors": sum(bool(r["trace"]["error"]) for r in rows),
        "blocked": sum(r["blocked"] for r in rows), "fallback": sum(r["calls"] for r in rows),
        "repeat_transcriptions": sum(r["repeat_transcriptions"] for r in rows),
        "lexical_outputs": sum(r["lexical"] > 0 for r in rows),
        "lexical_tokens": sum(r["lexical"] for r in rows),
        "nonempty": sum(r["output"]["text"] for r in rows),
        "reference_words": len(words), "word_edits": sum(words),
        "wer": sum(words) / len(words) if words else None,
        "threads": distribution(r["threads"] for r in rows),
        "ms": {key: distribution(r["ms"][key] for r in rows) for key in rows[0]["ms"]},
        "callback_overruns": sum(r["ms"]["callback"] > 32 for r in rows),
        "arrival_overruns": sum(r["ms"]["arrival_lag"] > 32 for r in rows),
        "slow_endpoints": sum(r["ms"]["endpoint"] > 1000 for r in rows),
    }


def group(pairs):
    a, b = zip(*pairs, strict=True)
    return {
        "stock": summary(a), "zero": summary(b),
        "digest_changes": sum(x["output"]["digest"] != y["output"]["digest"] for x, y in pairs),
        "paired_endpoint_delta_ms": distribution(y["ms"]["endpoint"] - x["ms"]["endpoint"] for x, y in pairs),
    }


def redact(entry):
    return {**entry, "output": {p: v for p, v in entry["output"].items() if p != "digest"}}


def compare(rows, batches):
    index = evidence(rows, batches)
    pairs = [
        (a, b) for i in (0, 1)
        for a, b in zip(index[i, "stock"]["primary"], index[i, "zero"]["primary"], strict=True)
    ]
    nonzero = [(a, b) for a, b in pairs if a["kind"] != "zero"]
    grouped = {k: group([(a, b) for a, b in pairs if a["kind"] == k]) for k in GROUPS}
    grouped.update(all=group(pairs), nonzero=group(nonzero))
    admission = {}
    vad_match = True
    for mode in MODES:
        records = []
        for i in (0, 1):
            a = index[i, "stock"]["admission"][mode]
            b = index[i, "zero"]["admission"][mode]
            records.extend(a)
            for baseline, candidate in zip(a, b, strict=True):
                vad_match &= all(baseline[k] == candidate[k] for k in baseline if k != "peak_probability")
                vad_match &= abs(baseline["peak_probability"] - candidate["peak_probability"]) <= 1e-5
        admission[mode] = {k: admission_summary([r for r in records if r["kind"] == k]) for k in GROUPS}
    probes = []
    probe_valid = []
    for i in (0, 1):
        a, b = (index[i, arm]["checks"] for arm in ARMS)
        probe_valid.append(checks(a, b))
        for arm, rec in zip(ARMS, (a, b)):
            report = {k: rec[k] for k in ("cancel", "in_flight", "wall_ms", "cpu_ms")}
            for k in ("zero_to_signal", "signal_to_zero", "prefetch"):
                report[k] = {kind: redact(e) for kind, e in rec[k].items()} if k == "prefetch" else redact(rec[k])
            probes.append({"block": i, "arm": arm, **report})
    baseline = grouped["nonzero"]["stock"]
    treatment = grouped["nonzero"]["zero"]
    ratio = treatment["ms"]["cpu"]["total"] / baseline["ms"]["cpu"]["total"]
    delta = treatment["ms"]["endpoint"]["p95"] - baseline["ms"]["endpoint"]["p95"]
    gates = {
        "healthy_and_zero_suppressed": all(clean(a, "stock") and clean(b, "zero") for a, b in pairs),
        "nonzero_exact": len(nonzero) == 32 and all(equal_nonzero(a, b) for a, b in nonzero),
        "prefetch_and_cancellation": all(probe_valid),
        "vad_repeated": vad_match,
        "nonzero_cpu": ratio <= SPEC["decision"]["max_nonzero_cpu_ratio"],
        "nonzero_endpoint_tail": delta <= SPEC["decision"]["max_nonzero_p95_delta_ms"],
        "no_added_callback_overruns": all(b["ms"]["callback"] <= 32 or a["ms"]["callback"] > 32 for a, b in pairs),
    }
    suppressed = grouped["zero"]["stock"]["lexical_outputs"] - grouped["zero"]["zero"]["lexical_outputs"]
    decision = "no_go"
    if all(gates.values()):
        decision = "forced_endpoint_reduction" if suppressed > 0 else "no_forced_lexical_opportunity"
    return {
        "decision": {
            "outcome": decision, "gates": gates, "fewer_forced_lexical_outputs": suppressed,
            "nonzero_cpu_ratio": ratio, "nonzero_tail_delta_ms": delta,
            "isolated_zero_endpoints": admission["isolated"]["zero"]["exact_zero_endpoints"],
            "isolated_word_openings": admission["isolated"]["word"]["clips_opened"],
            "continuous_zero_endpoints": sum(g["exact_zero_endpoints"] for g in admission["continuous"].values()),
            "live_claim": False, "change_default": False,
        },
        "groups": grouped, "admission": admission, "probes": probes,
        "startup": [{k: b[k] for k in ("arm", "block", "startup", "process_cpu_ms")} for b in batches],
        "admission_costs": [{"block": b["block"], "arm": b["arm"],
                             "cpu_ms": b["admission"]["cpu_ms"], "wall_ms": b["admission"]["wall_ms"]} for b in batches],
    }
