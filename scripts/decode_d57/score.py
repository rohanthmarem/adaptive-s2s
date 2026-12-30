from __future__ import annotations

from collections import Counter

from scripts.decode_d55.score import distribution

from . import ARMS, CAPACITIES, NS, RATE, TICK, protocol, require

LANES = ("listener", "foreground", "asr", "joint")


def endpoints(samples, origin):
    require(type(samples) is int and samples > 0 and type(origin) is int, "schedule")
    return [origin + n * NS // RATE for n in (*range(TICK, samples, TICK), samples)]


def timing(due, completions):
    require(len(due) == len(completions) > 0, "timing denominator")
    latency, excess, outcomes = [], [], []
    for i, (at, end) in enumerate(zip(due, completions, strict=True)):
        if end is not None:
            require(type(end) is int and end >= at, "early completion")
            latency.append(end - at)
        if i + 1 < len(due):
            if end is None:
                outcomes.append("unfinished")
            else:
                excess.append(max(0, end - due[i + 1]))
                outcomes.append("miss" if excess[-1] else "pass")
    return dict(deadlines=len(outcomes), misses=outcomes.count("miss"), passes=outcomes.count("pass"),
                unfinished=outcomes.count("unfinished"), excess_ns=sum(excess), max_excess_ns=max(excess, default=0),
                latency_ns=distribution(latency), outcome=outcomes, observed=latency)


def signature(row):
    return row["identity"] | dict(
        alignment=row["alignment"], word_count=row["word_count"], frames=row["reply"]["frames"],
        input_packets=[p["pcm"] for p in row["packets"]],
        scores=[p.get("score") for p in row["packets"]],
        native_updates=[[e["samples"], e["stop"], e["lines"]] for e in row["updates"]],
    )


def parity(a, b):
    require((a["arm"], b["arm"]) == ARMS and a["slot"] == b["slot"] and a["samples"] == b["samples"], "pair")
    left, right = signature(a), signature(b)
    keys = sorted(k for k in set(left) | set(right) if k not in left or k not in right or left[k] != right[k])
    if a["outcome"] != "complete" or b["outcome"] != "complete":
        keys.append("refused")
    accepted = left["status"] == right["status"] == "accepted"
    return dict(slot=a["slot"], exact=not keys, mismatches=keys, accepted=accepted and not keys,
                stall_increase=accepted and b["reply"]["stall"] > a["reply"]["stall"])


def decision(stage, arms, pairs):
    require(stage in CAPACITIES and set(arms) == set(ARMS), "stage")
    gate = protocol()["gate"]
    a, b = (arms[name] for name in ARMS)
    x, y = a["lanes"], b["lanes"]
    listener_saved = x["listener"]["misses"] - y["listener"]["misses"]
    excess_saved = x["listener"]["excess_ns"] - y["listener"]["excess_ns"]
    numerator, denominator = gate["process_cpu_total_lte_ratio"]
    checks = dict(
        pairs=[p["slot"] for p in pairs] == list(range(gate["complete_pairs"])),
        parity=all(p["exact"] for p in pairs),
        releases=sum(p["accepted"] for p in pairs) >= gate["matched_accepted_min"],
        no_refusals=a["refusals"] == b["refusals"] == 0,
        coverage=all(lane["deadlines"] == 392 and lane["unfinished"] == 0
                     for lanes in (x, y) for lane in lanes.values()),
        saturation=min(a["real_pressure"], b["real_pressure"]) > 0,
        listener_saved=listener_saved >= gate["listener_misses_reduced_min"],
        excess_saved=excess_saved >= gate["listener_excess_reduced_min_ns"],
        timely=all(y[k][m] == 0 for k in ("listener", "foreground") for m in ("misses", "excess_ns", "max_excess_ns")),
        stall=not any(p["stall_increase"] for p in pairs),
    )
    for name in gate["no_worse_lanes"]:
        checks[name] = all(y[name][k] <= x[name][k] for k in gate["lane_totals"])
    for name in gate["no_worse_total_and_max_ns"]:
        src, dst = a["tail_ns"][name], b["tail_ns"][name]
        checks["tail_" + name] = (src["n"] == dst["n"] > 0 and dst["sum"] <= src["sum"] and dst["max"] <= src["max"])
    for scope in gate["cpu_scopes"]:
        k = scope + "_cpu_ns"
        checks[k] = 0 < b[k] * denominator <= a[k] * numerator
    failures = sorted(k for k, ok in checks.items() if not ok)
    outcome = "veto"
    if stage == "stress":
        outcome = "stress_only"
    elif not failures:
        outcome = "development_followup"
    elif not checks["saturation"] and all(checks[k] for k in ("pairs", "parity", "no_refusals", "coverage")):
        outcome = "inconclusive"
    return dict(qualified=outcome == "development_followup", outcome=outcome, failed=failures,
                listener_misses_reduced=listener_saved, listener_excess_reduced_ns=excess_saved)


def completions(row):
    due = endpoints(row["samples"], row["origin"])
    stamps = {k: [None] * len(due) for k in LANES}
    for i, p in enumerate(row["packets"]):
        stamps["asr"][i] = p.get("ready")
        stamps["foreground"][i] = p.get("front")
        if "front" in p and "ready" in p:
            stamps["joint"][i] = max(p["front"], p["ready"])
        stamps["listener"][i] = p.get("listener") if i + 1 < len(due) else (
            row.get("cue_ready") if row["identity"]["hard_code"] is not None else None)
    return {k: timing(due, series) for k, series in stamps.items()}


def transition(control, candidate):
    counts = Counter((a, b) for a, b in zip(control, candidate, strict=True))
    return dict(additional_passes=sum(v for (a, b), v in counts.items() if a != "pass" and b == "pass"),
                dropped_passes=sum(v for (a, b), v in counts.items() if a == "pass" and b != "pass"),
                transitions={a + "_to_" + b: counts[a, b] for a in ("pass", "miss", "unfinished")
                             for b in ("pass", "miss", "unfinished")})


def aggregate_lanes(series):
    totals = {}
    for k in LANES:
        parts = [r[k] for r in series]
        totals[k] = {f: sum(r[f] for r in parts) for f in ("deadlines", "passes", "misses", "unfinished", "excess_ns")}
        totals[k].update(max_excess_ns=max(r["max_excess_ns"] for r in parts),
                         latency_ns=distribution([t for r in parts for t in r["observed"]]))
    return totals


def pressure(row, packet, cap):
    if packet["depth"] != cap:
        return False
    prior = row["packets"][packet["oldest"]]
    return "ready" not in prior or prior["ready"] > packet["check"]


def tails(row):
    result = {}
    if row["outcome"] == "complete":
        eof = row["origin"] + row["samples"] * NS // RATE
        result.update(drained=row["lane"]["drained_ns"] - eof,
                      recognized=row["recognized"] - eof, cue=row["cue_ready"] - eof, closed=row["closed"] - eof,
                      end=row["end"] - eof, joined=row["lane"]["closed"] - row["lane"]["closing"],
                      drain=row["lane"]["drained_ns"] - row["lane"]["drain_begin_ns"])
        reply = row["reply"]
        if reply["request"] is not None:
            result.update(request=reply["request"] - eof, first_id=reply["steps"][0][1] - eof,
                          decision=reply["decision"] - eof)
        if reply["releases"]:
            result.update(first=reply["releases"][0] - eof, last=reply["releases"][-1] - eof, stall=reply["stall"])
    else:
        when = row["lane"]["refused_ns"]
        result.update(refusal=when - row["origin"], refused_elapsed=when - row["packets"][-1]["due"],
                      cancel_join=row["closed"] - when)
    return result


def aggregate(rows, series, cap):
    packets = [(row, p) for row in rows for p in row["packets"]]
    busy = [(r, p) for r, p in packets if pressure(r, p, cap)]
    calls = [c for row in rows for c in row["lane"]["calls"] if len(c) == 4]
    steps = [u for row in rows for u in row["updates"]]
    profile = [tails(row) for row in rows]
    latencies = {
        "arrival_lag": [p["start"] - p["due"] for _, p in packets],
        "admission": [p["submit"] - p["due"] for _, p in packets if "submit" in p],
        "oldest_age": [p["check"] - r["packets"][p["oldest"]]["submit"] for r, p in packets if p["depth"]],
        "oldest_scheduled_age": [p["check"] - r["packets"][p["oldest"]]["due"] for r, p in packets if p["depth"]],
        "wait": [p["wait"][1] - p["wait"][0] for _, p in packets if "wait" in p],
        "wait_cpu": [p["wait_cpu"] for _, p in packets if "wait_cpu" in p],
        "time_to_wait": [p["wait"][0] - p["due"] for _, p in packets if "wait" in p],
        "saturated_time_to_retire": [p["retired"] - p["due"] for _, p in busy],
        "queue": [begin - posted for posted, begin, _, _ in calls],
        "service": [end - begin for _, begin, end, _ in calls],
        "partial": [u["end"] - u["start"] for u in steps if not u["stop"]],
        "stop": [u["end"] - u["start"] for u in steps if u["stop"]],
        "published": [u["published"] - u["end"] for u in steps],
        "partial_from_due": [u["published"] - r["origin"] - u["samples"] * NS // RATE
                             for r in rows for u in r["updates"] if not u["stop"]],
        "stop_from_eof": [u["published"] - r["origin"] - r["samples"] * NS // RATE
                          for r in rows for u in r["updates"] if u["stop"]],
        "retirement": [p["retired"] - p["start"] for _, p in packets],
        "listener_work": [p["listener"] - p["listener_begin"] for _, p in packets if p.get("score") is not None],
        "pressure_listener": [p["listener"] - p["due"] for _, p in busy if p.get("score") is not None],
        "pressure_asr": [p["ready"] - p["due"] for _, p in busy if "ready" in p],
        "turn": [r["end"] - r["start"] for r in rows],
        "turn_setup": [r["origin"] - r["start"] for r in rows],
        "asr_setup": [r["asr_setup"] for r in rows],
        "push_cpu": [c[3] for c in calls],
        "voice_discarded": [job["wall_ns"] for r in rows for job in r["reply"]["work"] if not job["released"]],
        "voice_released": [job["wall_ns"] for r in rows for job in r["reply"]["work"] if job["released"]],
        "teardown": [r["closed"] - r["lane"]["closing"] for r in rows],
        "settle": [r["settled"] - r["end"] for r in rows],
    }
    names = set().union(*profile) | set(protocol()["gate"]["no_worse_total_and_max_ns"])
    owner_cpu = sum(c[3] for c in calls) + sum(s[2] for r in rows for s in r["lane"]["stages"].values())
    scheduled = sum((r["samples"] + TICK - 1) // TICK for r in rows)
    delivered = sum("ready" in p for _, p in packets)
    return dict(turns=len(rows), status_counts=dict(Counter(r["identity"]["status"] for r in rows)),
                alignment_counts=dict(Counter(r["alignment"] for r in rows)),
                refusals=sum(r["outcome"] == "refused" for r in rows),
                samples=sum(r["samples"] for r in rows), scheduled_packets=scheduled, arrivals=len(packets),
                not_reached=scheduled - len(packets), submitted=sum("submit" in p for _, p in packets),
                native_pushes=len(calls), owner_completed=delivered, unfinished=scheduled - delivered,
                delivered_samples=sum(min(TICK, r["samples"] - p["seq"] * TICK) for r, p in packets if "ready" in p),
                listener_scored=sum(p.get("score") is not None for _, p in packets),
                stop_calls=sum(u["stop"] for u in steps), partial_calls=sum(not u["stop"] for u in steps),
                unretired_on_cancel=sum(r["lane"].get("unretired_at_cancel", 0) for r in rows),
                unfinished_on_cancel=sum(r["lane"].get("unfinished_at_cancel", 0) for r in rows),
                suppressed_updates=sum(r["lane"]["suppressed"] for r in rows),
                depth_histogram=[sum(p["depth"] == i for _, p in packets) for i in range(cap + 1)],
                peak_reserved=max(r["lane"]["peak_reserved"] for r in rows),
                capacity_waits=len(latencies["wait"]), real_pressure=len(busy),
                affected_turns=sum(any(pressure(r, p, cap) for p in r["packets"]) for r in rows),
                ring_bytes=(cap + 1) * 4 * TICK, owner_calls_and_stages_cpu_ns=owner_cpu,
                turn_cpu_ns=sum(r["cpu"] for r in rows), foreground_cpu_ns=sum(r["foreground_cpu"] for r in rows),
                capture_cpu_ns=sum(r["capture_cpu"] for r in rows), callback_cpu_ns=sum(u["cpu"] for u in steps),
                lanes=aggregate_lanes(series), time_ns={k: distribution(v) for k, v in latencies.items()},
                tail_ns={k: distribution([t[k] for t in profile if k in t]) for k in sorted(names)})


def compare(rows, stage):
    cap = CAPACITIES[stage]
    inputs = {arm: [r for r in rows if r["arm"] == arm] for arm in ARMS}
    stats = {arm: [completions(r) for r in values] for arm, values in inputs.items()}
    paired = [parity(a, b) for a, b in zip(inputs["wait"], inputs["listen"], strict=True)]
    changes, exposed_changes = {}, {}
    exposed = [pressure(a, x, cap) or pressure(b, y, cap)
               for a, b in zip(inputs["wait"], inputs["listen"], strict=True)
               for x, y in zip(a["packets"], b["packets"]) if x["samples"] < a["samples"]]
    pressure_by_slot = {(r["slot"], p["seq"]) for r in rows for p in r["packets"]
                        if p["samples"] < r["samples"] and pressure(r, p, cap)}
    mask = [(r["slot"], i) in pressure_by_slot for r in inputs["wait"] for i in range((r["samples"] - 1) // TICK)]
    for lane in LANES:
        labels = [[outcome for r in stats[arm] for outcome in r[lane]["outcome"]] for arm in ARMS]
        changes[lane] = transition(*labels)
        exposed_changes[lane] = transition(*[[v for v, use in zip(side, mask, strict=True) if use] for side in labels])
    arms = {k: aggregate(inputs[k], stats[k], cap) for k in ARMS}
    exact = sum(p["exact"] for p in paired)
    accepted = sum(p["accepted"] for p in paired)
    counts = Counter(key for p in paired for key in p["mismatches"])
    return dict(permits=cap, arms=arms, changes=changes, exact_pairs=exact, matched_accepted=accepted,
                pressured_deadlines_either=sum(mask), pressured_deadlines_both_reached=sum(exposed),
                pressure_changes=exposed_changes,
                matched_declines=exact - accepted, mismatches=dict(counts),
                stall_regressions=sum(p["stall_increase"] for p in paired),
                cold={k: aggregate(inputs[k][:1], stats[k][:1], cap) for k in ARMS},
                warm={k: aggregate(inputs[k][1:], stats[k][1:], cap) for k in ARMS},
                decision=decision(stage, arms, paired))
