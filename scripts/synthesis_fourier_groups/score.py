from __future__ import annotations

import json
import math
from statistics import fmean

from .study import ARMS, CASES, DISRUPTION, PILOT, jobs, seal


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def timing(pairs):
    measurements = {}
    for arm in ARMS:
        values = [item[arm] for item in pairs]
        if any(not math.isfinite(x) or x <= 0 for x in values):
            raise ValueError("Invalid timing")
        measurements[arm] = dict(mean_ms=fmean(values), p95_ms=p95(values))
    deltas = [row["C"] - row["A"] for row in pairs]
    a, b, c = (measurements[arm] for arm in ARMS)
    return dict(
        n=len(pairs), arms=measurements, C_over_A=c["mean_ms"] / a["mean_ms"],
        C_p95_over_A=c["p95_ms"] / a["p95_ms"], B_over_A=b["mean_ms"] / a["mean_ms"],
        C_over_B=c["mean_ms"] / b["mean_ms"], paired_mean_delta_ms=fmean(deltas), paired_p95_delta_ms=p95(deltas),
        paired_max_delta_ms=max(deltas), faster=sum(value < 0 for value in deltas),
    )


def summarize(records):
    audits, mismatches, pairs = {}, [], {}
    for name, job in jobs():
        if job["kind"] not in ("timing", "trace"):
            continue
        data = records[name]
        arm = job["arm"]
        if data["arm"] != arm or data["backend"] != ("fourier" if arm == "A" else "grouped"):
            raise ValueError("Wrong experimental arm")
        samples = [("warm", case, item) for case, item in zip(job["positions"], data["warm"], strict=True)]
        if job["kind"] == "timing":
            if data["counters"]:
                raise ValueError("Instrumentation in a timing trial")
            samples.append(("cold", job["cold"], data["cold"]))
        elif data["cold"] is not None:
            raise ValueError("Unexpected cold trace")
        for phase, case, item in samples:
            audit = item["audit"]
            if (item["case"] != case or [audit["voice"], audit["target"], audit["phrase"]] != CASES[case]
                    or audit["returned"] != audit["published"] or audit["published_n"] <= 0
                    or audit["raw_n"] <= 0 or audit["token_count"] <= 0):
                raise ValueError("Bad synthesis record")
            if audits.setdefault(case, audit) != audit:
                mismatches.append(dict(process=name, phase=phase, case=case))
            if job["kind"] == "timing":
                key = phase, job["block"], case
                pairs.setdefault(key, {})[arm] = item["timing"]
    schedule = []
    for (phase, block, case), arms in pairs.items():
        if set(arms) != set(ARMS):
            raise ValueError("Unpaired timings")
        schedule.append(dict(phase=phase, block=block, case=case, arms=arms))
    warm = [row for row in schedule if row["phase"] == "warm"]
    cold = [row for row in schedule if row["phase"] == "cold"]
    if (len(warm), len(cold)) != (PILOT["per_arm"]["steady"], PILOT["per_arm"]["cold"]):
        raise ValueError("Incomplete timing records")

    def compare(rows, field):
        return timing([{arm: item["arms"][arm][field] for arm in ARMS} for item in rows])

    summary = {key: compare(warm, key) for key in ("first_ms", "full_ms", "cpu_ms", "onset_ms", "first_cpu_ms")}
    summary.update({key: compare(cold, key) for key in ("cold_ms", "cold_cpu_ms")})
    by_case = [compare([row for row in warm if row["case"] == case], "first_ms") for case in range(len(CASES))]
    return dict(summary=summary, per_case_first=by_case, paired_rows=schedule,
                mismatches=mismatches, audit=[audits[i] for i in range(len(CASES))])


def groups(records):
    counters = {}
    durations = {}
    for arm in ("B", "C"):
        rows = records["trace-" + arm]["counters"]
        if len(rows) != 12:
            raise ValueError("Missing operator measurements")
        for index, row in enumerate(rows):
            bound = 1 if arm == "B" else 4 if index < 6 else 3
            if (row["calls"] != len(CASES) or row["elapsed_ns"] <= 0 or not 1 <= row["peak"] <= bound
                    or row["pooled"] != (len(CASES) if arm == "C" else 0)
                    or not 0 <= row["transformed"] <= len(CASES)):
                raise ValueError("Unexpected group accounting")
        counters[arm] = rows
        durations[arm] = sum(row["elapsed_ns"] for row in rows) / 1e6
    if len({row["transformed"] for rows in counters.values() for row in rows}) != 1:
        raise ValueError("Fourier routing changed")
    return dict(counters=counters, total_ms=durations, B_over_C=durations["B"] / durations["C"])


def safety(records):
    problems = []
    controls = records["interrupt-A"]
    expected = [(mode, delay) for mode in DISRUPTION["modes"] for delay in DISRUPTION["delays_ms"]]
    maxima = {}
    events = {}
    limits = PILOT["safety"]
    for name in ("interrupt-A", "interrupt-C", "inflight-C"):
        rows = records[name]["events"]
        events[name] = rows
        extra = name == "inflight-C"
        request = [("direct_cancel", None)] if extra else expected
        if [(row["mode"], row["delay_ms"]) for row in rows] != request or records[name]["arm"] != name[-1]:
            raise ValueError("Interrupted cases changed")
        if records[name]["expected"] != controls["expected"]:
            problems.append([name, "recovery_changed"])
        for row in rows:
            idle = row["idle_ms"]
            if (row["stage"] not in ("utterance", "vocoder") or row["calls"] != 1
                    or row["stale_return_lengths"] != [0] or row["stale_publication_lengths"]
                    or row["queued_stale_starts"] or not row["recovered"]
                    or row["release_ms"] is None or not 0 <= row["release_ms"] <= limits["max_exit_ms"]
                    or idle is None or not 0 <= idle <= limits["max_exit_ms"]):
                problems.append([name, row["mode"], row["delay_ms"]])
            if extra:
                begin, end = row["group_epoch"]
                if row["stage"] != "vocoder" or not begin or begin % 2 != 1 or begin != end:
                    problems.append([name, "outside_group"])
        if not extra:
            maxima[name] = {mode: max((row["idle_ms"] for row in rows if row["mode"] == mode
                                       and row["idle_ms"] is not None), default=0) for mode in DISRUPTION["modes"]}
    for mode, value in maxima["interrupt-C"].items():
        if value - maxima["interrupt-A"][mode] > limits["max_exit_increase_ms"]:
            problems.append([mode, "increased_exit_time"])
    return dict(events=events, maxima_ms=maxima, failures=problems)


def decide(rows, diagnostic, cancellation):
    rules = PILOT["gates_all_required"]
    summary = rows["summary"]
    return dict(
        group_ratio=diagnostic["B_over_C"] >= rules["group_ratio_B_over_C_min"],
        warm_first=summary["first_ms"]["C_over_A"] <= rules["warm_first_mean_C_over_A_max"],
        warm_p95=summary["first_ms"]["C_p95_over_A"] <= rules["warm_first_p95_C_over_A_max"],
        warm_full=summary["full_ms"]["C_over_A"] <= rules["warm_full_mean_C_over_A_max"],
        warm_cpu=summary["cpu_ms"]["C_over_A"] <= rules["warm_cpu_mean_C_over_A_max"],
        cold_mean=summary["cold_ms"]["C_over_A"] <= rules["cold_mean_C_over_A_max"],
        safety=not cancellation["failures"], equality=not rows["mismatches"],
    )


def score(panel, lock):
    if seal(panel, lock["identity"]) != lock:
        raise ValueError("Pilot records changed after sealing")
    records = {name: json.loads((panel / name / "record.json").read_text()) for name, _ in jobs()}
    rows = summarize(records)
    diagnostic = groups(records)
    cancellation = safety(records)
    return rows | dict(groups=diagnostic, interruptions=cancellation, gates=decide(rows, diagnostic, cancellation))
