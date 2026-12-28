from __future__ import annotations

from collections import Counter
from math import isclose
from statistics import fmean, median


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        return {"n": 0}
    q = (len(ordered) - 1) * 0.95
    i = int(q)
    return {
        "n": len(ordered), "total": sum(ordered), "mean": fmean(ordered), "median": median(ordered),
        "p95": ordered[i] + (q - i) * (ordered[min(i + 1, len(ordered) - 1)] - ordered[i]),
        "max": ordered[-1], "min": ordered[0],
    }


def validate(obs, expected):
    calls = obs["partial_returns"]
    previous = 0
    last = 0
    if len(calls) != expected:
        raise ValueError("Incomplete return ledger")
    for samples, time in calls:
        if not (samples > previous and last <= time <= obs["terminal_ms"]):
            raise ValueError("Nonmonotonic return ledger")
        previous, last = samples, time
    if not obs["sent"]:
        if (obs["reason"] not in ("no_gate", "no_partial") or obs["at_risk_ms"]
                or any(obs[k] is not None for k in ("dispatch_ms", "selected", "availability_ms", "revoke_ms"))):
            raise ValueError("Unsent candidate has work")
        return
    index = obs["selected"]
    if not 0 <= index < len(calls) or calls[index][1] != obs["availability_ms"]:
        raise ValueError("Unobserved candidate")
    if index + 1 < len(calls) and calls[index + 1][1] < obs["gate_ms"]:
        raise ValueError("Stale selection")
    deadline = obs["terminal_ms"] if obs["revoke_ms"] is None else obs["revoke_ms"]
    if (not 0 <= obs["availability_ms"] <= obs["gate_ms"] <= obs["dispatch_ms"] <= deadline <= obs["terminal_ms"]
            or not isclose(deadline - obs["dispatch_ms"], obs["at_risk_ms"], abs_tol=1e-6)
            or (obs["reason"] == "match") != (obs["revoke_ms"] is None)
            or (obs["strict_match"] and (not obs["strict_available"] or obs["reason"] != "match"))):
        raise ValueError("Clock or outcome mismatch")


def pair(stock, tap):
    if (stock["window"] != tap["window"] or stock["samples"] != tap["samples"]
            or any(r["frames"] * 512 != r["samples"] for r in (stock, tap)) or stock["observations"]):
        raise ValueError("Unpaired window or contaminated control")
    obs, ends = tap["observations"], tap["endpoints"]
    if len(obs) != len(ends) + tap["abandoned"] or tap["partials"] != sum(tap["partial_counts"]):
        raise ValueError("Missing endpoint or rejection")
    for event, count in zip(obs, tap["partial_counts"], strict=True):
        validate(event, count)
    if not ends:
        reason = "no_endpoint"
    elif len(ends) != 1:
        reason = "split"
    elif tap["abandoned"] or tap["unfinished"]:
        reason = "abandoned"
    else:
        reason = obs[0]["reason"]
    hit = reason == "match"
    opportunity = obs[0]["at_risk_ms"] if hit else 0.0
    comparable = stock["parity"] == tap["parity"] and len(ends) == len(stock["endpoints"])
    endpoint_delta = [
        b["endpoint"] - a["endpoint"]
        for a, b in zip(stock["endpoints"], ends, strict=True)
    ] if comparable else []
    guarded = max(0.0, opportunity - max(0.0, endpoint_delta[0])) if hit and comparable else 0.0
    return {
        "reason": reason, "parity": comparable, "partial_parity": stock["partial_parity"] == tap["partial_parity"],
        "opportunity_ms": opportunity, "stock_capped_ms": guarded, "endpoint_delta_ms": endpoint_delta,
        "strict_ms": opportunity if hit and obs[0]["strict_match"] else 0.0,
        "sent": sum(event["sent"] for event in obs),
        "rejected": sum(event["sent"] for event in obs) - int(hit),
        "rejected_ms": sum(event["at_risk_ms"] for event in obs) - opportunity,
        "availability_to_gate_ms": [e["gate_ms"] - e["availability_ms"] for e in obs if e["sent"]],
        "dispatch_after_last_word_ms": [
            terminal["last_word"] - (event["terminal_ms"] - event["dispatch_ms"])
            for terminal, event in zip(ends, obs[:len(ends)], strict=True) if event["sent"]
        ],
    }


def tally(rows):
    endpoints = [t for r in rows for t in r["endpoints"]]
    return {
        "windows": len(rows), "samples": sum(r["samples"] for r in rows), "endpoints": len(endpoints),
        "splits": sum(len(r["endpoints"]) > 1 for r in rows), "abandoned": sum(r["abandoned"] for r in rows),
        "missing": sum(not r["endpoints"] for r in rows), "unfinished": sum(r["unfinished"] for r in rows),
        "partials": sum(r["partials"] for r in rows), "revisions": sum(r["revisions"] for r in rows),
        "unconsumed_abandoned_samples": sum(r["unconsumed"] for r in rows),
        "threads": distribution(r["threads"] for r in rows),
        "endpoint_ms": distribution(t["endpoint"] for t in endpoints),
        "last_word_ms": distribution(r["endpoints"][-1]["last_word"] for r in rows if r["endpoints"]),
        "cpu_ms": distribution(r["cpu_ms"] for r in rows), "wall_ms": distribution(r["wall_ms"] for r in rows),
        "callback_max_ms": max(r["callbacks_max_ms"] for r in rows),
        "arrival_max_ms": max(r["arrival_max_ms"] for r in rows),
    }


def summarize(stock, tap):
    pairs = [pair(a, b) for a, b in zip(stock, tap, strict=True)]
    if len(pairs) != 36 or len({r["window"] for r in tap}) != 36:
        raise ValueError("Expected the complete 36-window population")
    arms = {"stock": tally(stock), "tap": tally(tap)}
    observations = [o for r in tap for o in r["observations"]]
    parity = all(p["parity"] and p["partial_parity"] for p in pairs)
    reference = dict(samples=2498048, endpoints=46, splits=10, missing=2, unfinished=2, abandoned=2)
    gates = {
        "parity": parity, "prior_geometry": all(arm[k] == v for arm in arms.values() for k, v in reference.items()),
        "gross_ge_200": fmean(p["opportunity_ms"] for p in pairs) >= 200,
    }
    strict = sum(o["strict_available"] for o in observations)
    return {
        "scope": "AMI_36_train_only_passive_no_reply_or_output_device", "promotion": False,
        "gates": gates, "decision": "consider_active_test" if all(gates.values()) else "stop",
        "arms": arms, "window_reasons": dict(Counter(p["reason"] for p in pairs)),
        "turn_reasons": dict(Counter(o["reason"] for o in observations)),
        "changed_final_windows": sum(not p["parity"] for p in pairs),
        "changed_partial_windows": sum(not p["partial_parity"] for p in pairs),
        "strict_available_turns": strict, "strict_matches": sum(o["strict_match"] for o in observations),
        "strict_missing_zero_ms": distribution(p["strict_ms"] for p in pairs),
        "strict_observed_ms": distribution(p["strict_ms"] for p, r in zip(pairs, tap, strict=True)
                                           if len(r["observations"]) == 1 and r["observations"][0]["strict_available"]),
        "sent": sum(p["sent"] for p in pairs), "rejected": sum(p["rejected"] for p in pairs),
        "rejected_at_risk_ms": sum(p["rejected_ms"] for p in pairs),
        "opportunity_ms": distribution(p["opportunity_ms"] for p in pairs),
        "stock_capped_ms": distribution(p["stock_capped_ms"] for p in pairs),
        "endpoint_delta_ms": distribution(v for p in pairs for v in p["endpoint_delta_ms"]),
        "age_ms": distribution(v for p in pairs for v in p["availability_to_gate_ms"]),
        "dispatch_after_last_word_ms": distribution(v for p in pairs for v in p["dispatch_after_last_word_ms"]),
        "no_active_work": True,
    }
