from __future__ import annotations

import re
from math import ceil
from statistics import median

from . import ARMS, SPEED, TICK, encode, require, sha


def number(n):
    return type(n) is int and n >= 0


def valid(pin):
    return isinstance(pin, str) and re.fullmatch("[a-f0-9]{64}", pin)


def stats(values):
    items = sorted(values)
    return dict(n=len(items), p50=median(items), p95=items[ceil(.95 * len(items)) - 1], maximum=items[-1],
                total=sum(items))


def native(trace, packet_ends):
    arm = trace["arm"]
    if arm == "wheel":
        require("native" not in trace, "unexpected staging")
        return None
    log = iter(trace["native"])
    total = committed = processed = refreshed = 0
    groups = []
    updates = []
    positions = {r["received"] for r in trace["updates"] if not r["stop"]}

    def event(tag, value):
        row = next(log, [])
        require(len(row) == 5 and all(number(x) for x in row) and
                row[:4] == [tag, total, committed, processed] and (value is None or row[4] == value),
                "native event " + str(tag))
        return row[4]

    def refresh(final):
        nonlocal committed, processed, refreshed
        event(4, int(final))
        limit = total // 512 * 512 // TICK * TICK
        updates.append([total, (processed - committed) // TICK, (limit - processed) // TICK])
        committed = processed = limit
        refreshed = total
        event(5, 0)

    event(1, ARMS.index(arm))
    for total, call in zip(packet_ends, trace["lane"]["calls"], strict=True):
        if arm == "staged" and processed + 4 * TICK <= total // 512 * 512:
            processed += 4 * TICK
            duration = event(2, None)
            require(0 < duration <= call[2] - call[1], "group duration")
            groups.append(duration)
        if total in positions:
            refresh(False)
    event(3, 0)
    if total > refreshed:
        refresh(True)
    event(6, 1)
    require(next(log, None) is None and sum(x + y for _, x, y in updates) == committed // TICK,
            "unaccounted native work")
    return {"groups": len(groups), "stage_ns": sum(groups), "processed": committed,
            "refresh_end_staged_remaining": updates}


def checkpoints(trace, ends):
    updates = trace["updates"]
    require(updates and updates[-1]["stop"] is True and updates[-1]["received"] == ends[-1], "missing stop")
    calls = {n: c[1:3] for n, c in zip(ends, trace["lane"]["calls"], strict=True)}
    expected = []
    last = 0
    for end in ends:
        if end - last >= SPEED:
            expected.append(end)
            last = end
    previous = 0
    signature = []
    for index, row in enumerate(updates):
        n = row["received"]
        final = index == len(updates) - 1
        require(row["stop"] is final and n in calls and (final or n > previous), "refresh order")
        begin, end = trace["lane"]["stages"]["finish"][:2] if final else calls[n]
        require(number(row["cpu"]) and number(row["start"]) and number(row["end"]) and
                begin <= row["start"] <= row["end"] <= end, "refresh clock")
        require(all(valid(text) and type(done) is bool for text, done in row["lines"]), "refresh digest")
        signature.append([n, final, row["lines"]])
        previous = n
    cadence = [row["received"] for row in updates[:-1]] == expected
    complete = all(len(row["lines"]) == 1 and row["lines"][0][1] is row["stop"] for row in updates)
    return signature, cadence and complete


def observation(trace, row, arm):
    lane, blocks = trace["lane"], trace["blocks"]
    size = row["stop"] - row["start"]
    ends = [*range(TICK, size, TICK), size]
    require(trace["id"] == row["id"] and trace["samples"] == size and trace["arm"] == arm and
            valid(trace["pcm"]) and lane["pcm_sha256"] == trace["pcm"] and lane["arm"] == "worker" and
            lane["completed"] == len(ends) and 1 <= lane["peak_reserved"] <= 4, "packet coverage")
    require(all(lane[key] is True for key in ("released", "joined", "separate_thread")) and
            lane["origin"] == "capture" and "failure" not in lane, "owner leakage")
    timing = {k: [] for k in ("arrival", "dispatch", "queue", "service", "foreground", "completion", "owner_cpu")}
    last_end = last_front = 0
    for n, block, call in zip(ends, blocks, lane["calls"], strict=True):
        due, arrived, posted = block
        submit, begin, end, cpu = call
        require(all(number(x) for x in (*block, *call)) and n * 10**9 // SPEED == due and
                max(due, last_front) <= arrived <= submit <= posted and max(submit, last_end) <= begin <= end,
                "arrival or queue causality")
        last_end, last_front = end, posted
        values = (arrived - due, submit - arrived, begin - submit, end - begin, posted - due, end - due, cpu)
        for key, value in zip(timing, values, strict=True):
            timing[key].append(value)
    load, opening, finish, close = (lane["stages"][key] for key in ("load", "begin", "finish", "close"))
    for a, b, cost in (load, opening, finish, close):
        require(type(a) is type(b) is int and a <= b and number(cost), "owner stage")
    require(all(number(trace[k]) for k in ("setup_ns", "input_ns", "finish_begin", "recognized", "closed",
                                           "turn_cpu", "foreground_cpu")) and
            -trace["setup_ns"] <= load[0] <= load[1] <= opening[0] <= opening[1] <= 0 and
            last_front <= trace["finish_begin"] <= lane["drain_begin_ns"] <= lane["drained_ns"] and
            last_end <= lane["drained_ns"] <= finish[0] <= finish[1] <= trace["recognized"] <= close[0] <=
            close[1] <= trace["closed"] and trace["turn_cpu"] > 0, "terminal ordering")
    updates, cadence = checkpoints(trace, ends)
    require(valid(trace["text"]) and valid(trace["words"]) and number(trace["count"]), "terminal identity")
    if trace["error"] is None:
        require(lane["words_sha256"] == trace["words"] and trace["status"] == "ok" and trace["count"] > 0,
                "alignment consistency")
    else:
        require(trace["error"] in ("unusable_alignment", "alignment_text", "alignment_extent"), "failed owner")
    identity = {k: trace[k] for k in ("pcm", "text", "words", "count", "status", "error")}
    identity.update(updates=updates)
    eof = blocks[-1][0]
    due = [block[0] for block in blocks[1:]]
    excess = [max(0, call[2] - target) for call, target in zip(lane["calls"][:-1], due, strict=True)]
    foreground = [b[2] > t for b, t in zip(blocks[:-1], due, strict=True)]
    missed = [i for i, delta in enumerate(excess) if delta]
    intervals = {
        "eof_recognition": trace["recognized"] - eof, "actual_last_to_recognition": trace["recognized"] - blocks[-1][1],
        "eof_last_owner": last_end - eof, "eof_finish_begin": trace["finish_begin"] - eof,
        "drain": lane["drained_ns"] - lane["drain_begin_ns"], "terminal_queue": finish[0] - lane["drained_ns"],
        "terminal_service": finish[1] - finish[0], "stop": trace["updates"][-1]["end"] - trace["updates"][-1]["start"],
        "eof_stop_complete": trace["updates"][-1]["end"] - eof,
        "after_stop_through_alignment": finish[1] - trace["updates"][-1]["end"],
        "eof_close": trace["closed"] - eof, "setup_through_close": trace["setup_ns"] + trace["closed"],
        "owner_setup": load[1] - load[0], "setup": trace["setup_ns"], "input": trace["input_ns"],
        "turn_cpu": trace["turn_cpu"], "foreground_cpu": trace["foreground_cpu"],
        "owner_cpu": sum(timing["owner_cpu"]) + sum(stage[2] for stage in (load, opening, finish, close)),
    }
    return {
        "id": row["id"], "arm": arm, "identity": identity, "valid": cadence and trace["error"] is None,
        "deadlines": len(due), "missed": missed, "misses": len(missed), "foreground_misses": sum(foreground),
        "either_misses": sum(bool(e) or f for e, f in zip(excess, foreground, strict=True)),
        "peak_reserved": lane["peak_reserved"], "native": native(trace, ends),
        "packets_ns": {k: stats(v) for k, v in timing.items()} | {"positive_excess": stats(excess)},
        "ns": intervals | {"excess": sum(excess), "worst": max(excess)},
    }


def compare(base, candidate, gate):
    require([r["id"] for r in base] == [r["id"] for r in candidate] and len(base) == 4, "paired set")
    metrics = ("excess", "eof_recognition", "eof_stop_complete", "eof_close", "turn_cpu", "worst")
    changes = {m: [b["ns"][m] - a["ns"][m] for a, b in zip(base, candidate, strict=True)] for m in metrics}
    mismatches = []
    for a, b in zip(base, candidate, strict=True):
        diffs = [k for k in a["identity"] if a["identity"][k] != b["identity"][k]]
        if diffs or not (a["valid"] and b["valid"]):
            mismatches.append({"id": a["id"], "different": diffs, "valid": [a["valid"], b["valid"]]})

    def totals(rows):
        return {"misses": sum(r["misses"] for r in rows), "foreground": sum(r["foreground_misses"] for r in rows),
                "excess": sum(r["ns"]["excess"] for r in rows), "cpu": sum(r["ns"]["turn_cpu"] for r in rows),
                "worst": max(r["ns"]["worst"] for r in rows)}

    a, b = totals(base), totals(candidate)
    gates = {
        "identity": not mismatches,
        "misses": a["misses"] > 0 and b["misses"] <= gate["pooled_miss_ratio_max"] * a["misses"],
        "excess": a["excess"] > 0 and b["excess"] <= gate["pooled_positive_excess_ratio_max"] * a["excess"],
        "paired": sum(v < 0 for v in changes["excess"]) >= gate["positive_excess_improved_pairs_min"],
        "worst": b["worst"] - a["worst"] <= gate["worst_positive_excess_increase_ns_max"],
        "median_eof": median(changes["eof_recognition"]) <= gate["paired_eof_recognition_median_increase_ns_max"],
        "worst_eof": max(changes["eof_recognition"]) <= gate["paired_eof_recognition_worst_increase_ns_max"],
        "turn_cpu": b["cpu"] <= gate["turn_cpu_total_ratio_max"] * a["cpu"],
        "foreground": b["foreground"] - a["foreground"] <= gate["foreground_miss_increase_max"],
    }
    return {"control": a, "candidate": b, "delta_ns": changes, "mismatches": mismatches, "gates": gates,
            "passed": all(gates.values())}


def summary(plan, workers, build):
    q = plan["qualification"]
    grouped = {arm: [] for arm in ARMS}
    expected_ort = read_ort(plan)
    for idx, (worker, expected) in enumerate(zip(workers, q["workers"], strict=True)):
        arm, *ids = expected
        require(worker["index"] == idx and worker["arm"] == arm and worker["status"] == "complete"
                and worker["binary"] == {"library": build["stock" if arm == "wheel" else "library"], "ort": expected_ort}
                and worker["threads"] == 1, "worker provenance")
        for trace, index in zip(worker["runs"], ids, strict=True):
            grouped[arm].append(observation(trace, q["ordered"][index], arm))
    for arm, group in grouped.items():
        require([r["id"] for r in group] == [r["id"] for r in q["ordered"]] and
                sum(r["deadlines"] for r in group) == q["deadline_denominator_per_arm"], "missing exposure")
    for group in zip(*grouped.values(), strict=True):
        require(len({r["identity"]["pcm"] for r in group}) == 1 and
                group[0]["identity"]["pcm"] != plan["source"]["exclude_prior_float32_sha256"], "input mismatch")
    pairs = {arm: compare(grouped[arm], grouped["staged"], plan["gate"]) for arm in ARMS[:2]}
    totals = {}
    for arm, rows in grouped.items():
        totals[arm] = {key: sum(r[key] for r in rows) for key in ("deadlines", "misses", "foreground_misses", "either_misses")}
        totals[arm]["ns"] = {key: stats([r["ns"][key] for r in rows]) for key in rows[0]["ns"]}
        values = [trace for w in workers if w["arm"] == arm for trace in w["runs"]]
        timings = {k: [] for k in ("arrival", "queue", "service", "completion", "foreground")}
        for trace in values:
            for (due, arrival, posted), (submit, start, end, _) in zip(trace["blocks"], trace["lane"]["calls"], strict=True):
                for key, value in zip(timings, (arrival - due, start - submit, end - start, end - due, posted - due), strict=True):
                    timings[key].append(value)
        totals[arm]["packet_ns"] = {k: stats(v) for k, v in timings.items()}
    return {"study": "D51", "exposed_inputs": len(q["ordered"]), "asr_only": True, "promotion": False,
            "qualified": all(item["passed"] for item in pairs.values()), "pairs": pairs,
            "turns": grouped, "aggregate": totals, "exposure": plan["source"]["exposure"],
            "attribution": plan["source"]["attribution"], "license": plan["source"]["license_url"],
            "workers": [{k: v for k, v in worker.items() if k != "runs"} for worker in workers],
            "worker_sha256": [sha(encode(worker)) for worker in workers]}


def read_ort(plan):
    from . import MOONSHINE, read

    return read(MOONSHINE)["api"]["moonshine_voice/" + plan["native"]["ort"]]
