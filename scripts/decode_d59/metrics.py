from __future__ import annotations

from collections import Counter
from statistics import median

from scripts.reasoning_audio_repair.common import require

from .contract import ORDER, TRIPLES, prior


def verdict(gates):
    require(gates and all(type(ok) is bool for ok in gates.values()), "non_boolean_gate")
    failed = sorted(k for k, ok in gates.items() if not ok)
    return dict(gates=gates, failed=failed, passed=not failed)


def speed(stock, tiled, clause, limits):
    require(len(stock) == len(tiled) == len(clause) == 4
            and all(type(v) is int and v > 0 for v in (*stock, *tiled, *clause)), "onset_samples")
    diffs = [c - a for a, c in zip(stock, clause, strict=True)]
    return dict(
        paired_control=median(diffs) <= limits["paired_median_at_most_ns"],
        absolute=median(clause) <= limits["absolute_median_at_most_ns"],
        relative_control=100 * median(clause) <= limits["relative_median_percent_at_most"] * median(stock),
        earlier_control=max(diffs) < 0,
        earlier_tiles=all(c < b for b, c in zip(tiled, clause, strict=True)),
    )


def screen(native, fixtures, policy):
    after, head = native["prefix_after"], native["natural_after"]
    eligible = (native["reason"] == native["route"] == "clause" and type(after) is int
                and type(head) is int and 0 < after < head == policy["frozen_identity"]["head_after"])
    if not eligible:
        return dict(selection=native, pairs=[], **verdict({"eligible": False}))
    require(fixtures["study"] == "D56" and fixtures["matched"] is True
            and tuple(fixtures["order"]) == prior.ORDER, "historical_controls")
    warm, evidence = fixtures["summary"]["warm"], fixtures["evidence"]
    require(len(warm) == 8 and len(evidence) == 9, "historical_denominator")
    for i, row in enumerate(warm, 1):
        require(row["index"] == evidence[i]["index"] == i
                and row["variant"] == evidence[i]["variant"] == prior.ORDER[i], "historical_order")
    pairs = []
    for a, b in prior.PAIRS:
        ns = warm[b - 1]["ns"]
        stock, tiles = warm[a - 1]["ns"]["end_to_ready"], ns["end_to_ready"]
        steps = evidence[b]["voice"]["graph"]["steps_ns"]
        require(len(steps) == policy["frozen_identity"]["token_count_including_stop"]
                and all(type(s) is int and type(e) is int and 0 <= s < e
                        and (not i or steps[i - 1][1] <= s) for i, (s, e) in enumerate(steps)), "prior_steps")
        offset, issue = tiles - ns["request_to_ready"], steps[after - 1][1]
        decision = ns["end_to_decision"]
        require(steps[head - 1][1] <= ns["first_issued"] <= steps[head][0]
                and 0 <= offset and steps[-1][1] <= ns["request_to_decision"] <= ns["request_to_ready"]
                and decision == offset + ns["request_to_decision"], "prior_approval")
        floor = max(decision, offset + issue)
        pairs.append(dict(
            indices=[a, b], control_ns=stock, tiles_ns=tiles, end_to_floor_ns=floor, end_to_approval_ns=decision,
            request_to_issue_ns=issue, issue_lead_ns=ns["first_issued"] - issue,
            overlap_upper_ns=decision - offset - issue, end_to_issue_ns=offset + issue,
            voice_budget_vs_control_ns=stock * 4 // 5 - offset - issue,
            voice_budget_vs_tiles_ns=tiles * 4 // 5 - offset - issue,
            floor_minus_control_ns=floor - stock, floor_minus_tiles_ns=floor - tiles,
            approval_allows_20pct_control=5 * decision <= 4 * stock,
            approval_allows_20pct_tiles=5 * decision <= 4 * tiles,
        ))
    fields = ("control_ns", "tiles_ns", "end_to_floor_ns")
    points = [[p[k] for p in pairs] for k in fields]
    gates = speed(*points, policy["gates"])
    return dict(selection=native, pairs=pairs, **verdict({"eligible": True, **gates}),
                median_ns={k: median(p[k] for p in pairs) for k in pairs[0] if k.endswith("_ns")},
                worst_delta_ns={k: max(p[k] for p in pairs) for k in ("floor_minus_control_ns", "floor_minus_tiles_ns")},
                conditional_zero_voice=True, fixed_prior_clocks=True)


def disposition(traces, planned):
    result = dict(planned=planned, attempted=len(traces), unstarted=planned - len(traces), accepted=0, rejected=0,
                  unresolved=0, fallback=0, discarded_jobs=0, discarded_frames=0,
                  waste_wall_ns=0, waste_cpu_ns=0, waste_helper_cpu_ns=0)
    reasons, statuses = Counter(), Counter()
    for trace in traces:
        delivery = trace.get("delivery", {})
        status = delivery.get("status", "unresolved")
        statuses[status] += 1
        result[status if status in ("accepted", "unresolved") else "rejected"] += 1
        selection = trace.get("selection", {})
        if selection:
            reasons[selection["reason"]] += 1
            result["fallback"] += int(selection["route"] == "natural")
        jobs = trace.get("jobs", [])
        for index, work in enumerate(delivery.get("work", [])):
            if not work["released"]:
                result["discarded_jobs"] += 1
                result["discarded_frames"] += work["generated_frames"]
                result["waste_wall_ns"] += work["wall_ns"]
                result["waste_cpu_ns"] += work["thread_cpu_ns"]
                if index < len(jobs):
                    result["waste_helper_cpu_ns"] += sum(op[7] for op in jobs[index].get("ops", []) if len(op) == 12)
    return result | {"statuses": dict(statuses), "selections": dict(reasons)}


def assess(rows, policy):
    require(len(rows) == len(ORDER) and all(
        row["index"] == i and row["variant"] == ORDER[i] for i, row in enumerate(rows)
    ), "timing_order")
    limits = policy["gates"]
    names = ("control", "tiles", "clause")
    groups = {name: [rows[t[i]]["ns"] for t in TRIPLES] for i, name in enumerate(names)}
    keys = set(rows[0]["ns"])
    require(all(set(row["ns"]) == keys and all(type(n) in (int, float) for n in row["ns"].values())
                for row in rows), "clock_coverage")
    onset = [[r["end_to_ready"] for r in groups[name]] for name in names]
    gates = speed(*onset, limits)
    gates["all_work"] = not any(row["counts"][key] for row in rows for key in (
        "fallback", "discarded_jobs", "rejected", "dropped_jobs", "false_previews", "discarded_frames"))
    for key in ("projected_stall", "stall_without_new_pause"):
        gates[key] = all(row["ns"][key] == 0 for row in rows)
    for key in ("start_late_max", "max_full_tick_foreground"):
        gates[key] = max(row["ns"][key] for row in rows) <= limits["pacing_max_full_tick_foreground_and_start_late_ns"]
    paired = {}
    for i, reference in enumerate(names[:2]):
        changes = [{k: c[k] - a[k] for k in keys} for a, c in zip(groups[reference], groups["clause"], strict=True)]
        differences = [row["end_to_ready"] for row in changes]
        paired[reference] = dict(
            indices=[[t[i], t[2]] for t in TRIPLES], changes_ns=changes,
            median_delta_ns=median(differences), worst_delta_ns=max(differences),
            median_change_ns={k: median(d[k] for d in changes) for k in keys},
            worst_change_ns={k: max(d[k] for d in changes) for k in keys},
            median_gain_fraction=1 - median(onset[2]) / median(onset[i]),
        )
        gates["last_vs_" + reference] = max(
            row["end_to_last_release"] for row in changes
        ) <= limits["paired_last_release_worst_at_most_ns"]
        for key in ("turn_cpu", "request_cpu"):
            used = sum(row[key] for row in groups["clause"])
            base = sum(row[key] for row in groups[reference])
            require(min(used, base) > 0, "cpu_time")
            gates[key + "_vs_" + reference] = 100 * used <= limits[key + "_percent"] * base
    return dict(
        first=rows[0], warm=rows[1:], paired=paired, **verdict(gates),
        median_ns={arm: {k: median(r[k] for r in group) for k in keys} for arm, group in groups.items()},
        p95_ns={arm: {k: max(r[k] for r in group) for k in keys} for arm, group in groups.items()},
        total_ns={arm: {k: sum(r[k] for r in group) for k in keys} for arm, group in groups.items()},
        twenty_percent_vs_tiles=5 * median(onset[2]) <= 4 * median(onset[1]),
    )
