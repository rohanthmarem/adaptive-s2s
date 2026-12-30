import argparse
from statistics import median

from scripts.decode_d51 import digest, read, require
from scripts.decode_d51.score import stats, valid
from scripts.v6_d51_receipt import count, measure, publish, totals


ASR = "cb25f8ab238cbd88df851633139b64af8dc0e574af3889187ac8f9043d9e626c"
IMPLEMENTATION = "912d62b2339e406c7f7660f7ca06f545260ad769194eb7292ff26bef0055a1d4"
PROTOCOL = "a3e6e415403e85045e41d75460c7bb0705d614472b1408877e73f8831e253630"
ARMS = ("wheel", "rebuilt", "staged", "early")
BRANCH = {"order": list(ARMS), "absolute": ["wheel", "rebuilt"], "matched": "staged",
          "native_parent": "D51", "asr_seconds": 180}
SLOTS = {"eligible": 15, "anterior": 15, "other": 362}
COUNTERS = ("misses", "foreground_misses", "either_misses")
EVENTS = ("private", "committed", "discarded", "additional_encodes")
NATIVE = ("prepare", "ordinary", "commit", "refresh")
TRIGGERS = (4, 3, 4, 4)
DEADLINES = (98, 86, 108, 100)
TIMES = ("eof_recognition", "eof_stop_complete", "eof_close", "actual_last_to_recognition", "eof_last_owner",
         "stop", "drain", "input", "setup", "turn_cpu", "owner_cpu", "foreground_cpu", "residual_cpu", "worst", "excess")
CLOCKS = ("queue", "service", "completion", "arrival", "foreground")
DIFFERENCES = {"pcm", "text", "words", "count", "status", "error", "updates", "line_clock"}


def timing(raw, n, replay=None):
    if n == 0:
        require(raw is None and not replay, "unexpected duration")
        return None
    checked = measure(raw, n)
    result = {k: checked[k] for k in ("n", "p50", "p95", "maximum", "total")}
    if replay is not None:
        require(result == stats([count(x) for x in replay]), "inconsistent duration")
    return result


def misses(raw, n):
    values = {key: count(raw[key]) for key in COUNTERS}
    a, b, either = values.values()
    require(max(a, b) <= either <= min(n, a + b), "miss union")
    return values


def partition(raw, n):
    numbers = misses(raw, n)
    clocks = {k: timing(raw["ns"][k], n) for k in (*CLOCKS, "excess_ns")}
    total, worst = count(raw["excess_ns"]), count(raw["worst_ns"])
    require(count(raw["n"]) == n and total == clocks["excess_ns"]["total"] and worst == clocks["excess_ns"]["maximum"]
            and bool(total) == bool(numbers["misses"]) and worst <= total <= numbers["misses"] * worst,
            "partition extent")
    return numbers | {"n": n, "excess_ns": total, "worst_ns": worst, "ns": clocks}


def native(raw, turns, arm):
    events = {k: count(raw["events"][k]) for k in EVENTS}
    require(all(events[k] == sum(count(t["events"][k]) for t in turns) for k in EVENTS), "event totals")
    clocks = {}
    for k in NATIVE:
        durations = [v for t in turns for v in t["native_ns"][k]]
        clocks[k] = timing(raw["native_ns"][k], len(durations), durations)
    for row, limit in zip(turns, TRIGGERS, strict=True):
        log, sizes = row["events"], {k: len(row["native_ns"][k]) for k in NATIVE}
        require(sizes["prepare"] == log["private"] == log["committed"] + log["discarded"] <= limit
                and sizes["commit"] == log["committed"] and log["discarded"] == log["additional_encodes"]
                and sizes["commit"] + sizes["ordinary"] <= sizes["refresh"]
                and (arm == "early" or log["private"] == 0)
                and (arm != "wheel" or sizes["ordinary"] == 0), "encoder accounting")
    calls = None if arm == "wheel" else sum(len(row["native_ns"]["ordinary"]) for row in turns) + events["private"]
    return {"events": events, "native_ns": clocks, "encoder_calls": calls,
            "discard_reasons": {"reason_unrecorded": events["discarded"]},
            "ready_by_consumption": events["committed"],
            "ready_by_scheduled_demand_min": max(0, events["committed"] - raw["groups"]["anterior"]["misses"])}


def arm_summary(arm, raw, turns):
    require(len(turns) == 4 and count(raw["packets"]) == 396 and count(raw["deadlines"]) == 392
            and 1 <= count(raw["peak_reserved"]) <= 4 and set(raw["groups"]) == set(SLOTS), "ASR denominator")
    groups = {k: partition(raw["groups"][k], n) for k, n in SLOTS.items()}
    packet = {k: timing(raw["packet_ns"][k], 396) for k in CLOCKS}
    counts = misses(raw, 392)
    for row, n in zip(turns, DEADLINES, strict=True):
        require(type(row["valid"]) is bool and count(row["deadlines"]) == n, "turn coverage")
        misses(row, n)
        t = row["ns"]
        require(t["turn_cpu"] == t["owner_cpu"] + t["foreground_cpu"] + t["residual_cpu"]
                and 0 < t["owner_cpu"] <= t["turn_cpu"], "CPU attribution")
    for k in COUNTERS:
        require(counts[k] == sum(t[k] for t in turns) == sum(g[k] for g in groups.values()), "changed miss total")
    clocks = {k: timing(raw["ns"][k], 4, [t["ns"][k] for t in turns]) for k in TIMES}
    workers = {k: timing(raw["workers"][k], 2) for k in ("cpu_ns", "wall_ns", "import_ns", "peak_bytes")}
    require(all(2 * v["p50"] == v["total"] and v["p95"] == v["maximum"] for v in workers.values()),
            "worker timings")
    require(count(raw["turn_cpu_ns"]) == clocks["turn_cpu"]["total"]
            and count(raw["workers_cpu_ns"]) == workers["cpu_ns"]["total"] >= raw["turn_cpu_ns"]
            and count(raw["excess_ns"]) == clocks["excess"]["total"] == sum(g["excess_ns"] for g in groups.values())
            and clocks["worst"]["maximum"] == max(g["worst_ns"] for g in groups.values()), "timing totals")
    return counts | native(raw, turns, arm) | {
        "deadlines": 392, "groups": groups, "ns": clocks, "packet_ns": packet, "peak_reserved": raw["peak_reserved"],
        "invalid_turns": sum(not r["valid"] for r in turns),
        "excess_ns": raw["excess_ns"], "worst_ns": clocks["worst"]["maximum"],
        "completion_p95_ns": packet["completion"]["p95"], "setup_p50_ns": clocks["setup"]["p50"],
        "eof_p50_ns": clocks["eof_recognition"]["p50"], "eof_worst_ns": clocks["eof_recognition"]["maximum"],
        **{key + "_ns": clocks[key]["total"] for key in ("turn_cpu", "owner_cpu", "foreground_cpu", "residual_cpu")},
        "workers_cpu_ns": raw["workers_cpu_ns"], "workers_wall_ns": workers["wall_ns"]["total"],
        "workers_import_ns": workers["import_ns"]["total"], "peak_worker_bytes": workers["peak_bytes"]["maximum"],
    }


def differences(pair, base, target):
    problems = pair["mismatches"]
    require(isinstance(problems, list) and len(problems) <= 4, "identity count")
    reasons = {}
    for problem in problems:
        keys, flags = problem["different"], problem["valid"]
        require(isinstance(keys, list) and set(keys) <= DIFFERENCES and len(keys) == len(set(keys))
                and len(flags) == 2 and all(type(v) is bool for v in flags) and (keys or not all(flags)),
                "identity evidence")
        for name in [*keys, *([] if all(flags) else ["invalid"])]:
            reasons[name] = reasons.get(name, 0) + 1
    require(sum(not (a["valid"] and b["valid"]) for a, b in zip(base, target, strict=True))
            == reasons.get("invalid", 0), "invalid turn count")
    changes = {}
    for name in ("turn_cpu", "excess", "worst", "eof_recognition", "eof_stop_complete", "eof_close"):
        values = pair["delta_ns"][name]
        expected = [b["ns"][name] - a["ns"][name] for a, b in zip(base, target, strict=True)]
        require(values == expected and all(type(x) is int for x in values), "paired clock drift")
        changes[name] = values
    return reasons, changes


def displaced(pair, a, b, base, target):
    require(set(pair["groups"]) == set(SLOTS), "comparison partition")
    groups = {}
    for name, size in SLOTS.items():
        raw = pair["groups"][name]
        each = raw["by_clip"]
        require(len(each) == 4, "comparison support")
        keys = [*COUNTERS, "excess_ns", *(kind + k for kind in ("new_", "rescued_") for k in COUNTERS)]
        delta = {k: raw["delta"][k] for k in keys}
        left, right = a["groups"][name], b["groups"][name]
        for k, value in delta.items():
            require(type(value) is int and all(type(row[k]) is int for row in each)
                    and value == sum(row[k] for row in each), "group pairing")
            if k in (*COUNTERS, "excess_ns"):
                require(value == right[k] - left[k], "group difference")
        for k in COUNTERS:
            require(delta["new_" + k] <= right[k] and delta["rescued_" + k] <= left[k], "unpaired gains")
            for index, row in enumerate(each):
                n = TRIGGERS[index] if name != "other" else DEADLINES[index] - 2 * TRIGGERS[index]
                new, rescued = count(row["new_" + k]), count(row["rescued_" + k])
                require(new + rescued <= n <= size and row[k] == new - rescued, "miss displacement")
        groups[name] = delta
    for index, (left, right) in enumerate(zip(base, target, strict=True)):
        expected = {k: right[k] - left[k] for k in COUNTERS}
        expected["excess_ns"] = right["ns"]["excess"] - left["ns"]["excess"]
        require(all(v == sum(g["by_clip"][index][k] for g in pair["groups"].values())
                    for k, v in expected.items()), "unreconciled turn")
    return groups


def comparison(arm, pair, arms, turns):
    a, b = arms[arm], arms["early"]
    base, target = turns[arm], turns["early"]
    require(pair["control"] == totals(a) and pair["candidate"] == totals(b), "comparison totals")
    reasons, change = differences(pair, base, target)
    groups = displaced(pair, a, b, base, target)
    eof = change["eof_recognition"]
    improved = sum(x < 0 for x in change["excess"])
    positive = a["misses"] > 0 and a["excess_ns"] > 0
    gates = {
        "identity": not reasons, "paired": improved >= 3, "worst": b["worst_ns"] - a["worst_ns"] <= 10_000_000,
        "median_eof": median(eof) <= 10_000_000, "worst_eof": max(eof) <= 25_000_000,
        "foreground": b["foreground_misses"] <= a["foreground_misses"],
    }
    if arm == "staged":
        focus = a["groups"]["eligible"]
        positive = positive and focus["misses"] > 0 and focus["excess_ns"] > 0
        gates.update(misses=b["misses"] < a["misses"], excess=b["excess_ns"] < a["excess_ns"],
                     turn_cpu=b["turn_cpu_ns"] <= a["turn_cpu_ns"], workers_cpu=b["workers_cpu_ns"] <= a["workers_cpu_ns"],
                     either=b["either_misses"] <= a["either_misses"], eligible_misses=groups["eligible"]["misses"] < 0,
                     eligible_excess=groups["eligible"]["excess_ns"] < 0, new_anterior=groups["anterior"]["new_misses"] == 0)
        for group in ("anterior", "other"):
            gates[group] = groups[group]["misses"] <= 0 and groups[group]["excess_ns"] <= 0
    else:
        gates.update(misses=positive and b["misses"] * 10 <= a["misses"] * 9,
                     excess=positive and b["excess_ns"] * 5 <= a["excess_ns"] * 4,
                     turn_cpu=b["turn_cpu_ns"] * 10 <= a["turn_cpu_ns"] * 11,
                     workers_cpu=b["workers_cpu_ns"] * 10 <= a["workers_cpu_ns"] * 11)
    require(pair["positive_denominator"] is positive and pair["gates"] == gates and pair["passed"] is all(gates.values())
            and all(type(v) is bool for v in pair["gates"].values()), "comparison gate drift")
    return {
        "failed": sorted(k for k, passed in gates.items() if not passed), "positive_denominator": positive,
        "identity": not reasons, "mismatches": len(pair["mismatches"]), "mismatch_counts": reasons,
        "groups": groups, "misses_delta": b["misses"] - a["misses"],
        "paired_misses_p50": median(y["misses"] - x["misses"] for x, y in zip(base, target, strict=True)),
        "new_misses": sum(g["new_misses"] for g in groups.values()),
        "rescued_misses": sum(g["rescued_misses"] for g in groups.values()),
        "paired_eof_p50_ns": median(eof), "paired_eof_worst_ns": max(eof),
        "paired_excess_improved": improved, "paired_excess_p50_ns": median(change["excess"]),
        "paired_cpu_p50_ns": median(change["turn_cpu"]), "turn_cpu_delta_ns": sum(change["turn_cpu"]),
        "workers_cpu_delta_ns": b["workers_cpu_ns"] - a["workers_cpu_ns"],
    }


def project(screen):
    require(screen["study"] == "D53" and screen["asr_only"] is True and screen["promotion"] is False
            and screen["exposed_inputs"] == 4 and screen["branch"] == BRANCH
            and set(screen["turns"]) == set(screen["aggregate"]) == set(ARMS)
            and set(screen["pairs"]) == set(ARMS[:-1]) and len(screen["worker_sha256"]) == 8
            and all(valid(x) for x in screen["worker_sha256"]), "D53 scope")
    turns = screen["turns"]
    arms = {arm: arm_summary(arm, screen["aggregate"][arm], turns[arm]) for arm in ARMS}
    pairs = {arm: comparison(arm, screen["pairs"][arm], arms, turns) for arm in ARMS[:-1]}
    substitution = all(row["events"]["committed"] == n and row["events"]["discarded"] == 0
                       for row, n in zip(turns["early"], TRIGGERS, strict=True))
    inconclusive = any(not pair["positive_denominator"] for pair in pairs.values())
    passed = substitution and not inconclusive and all(not pair["failed"] for pair in pairs.values())
    require(screen["substitution"] is substitution and screen["inconclusive"] is inconclusive
            and screen["qualified"] is passed, "D53 decision")
    return {
        "study": "D53", "exposed_inputs": 4, "samples_per_arm": 504800, "packet_count_per_arm": 396,
        "origin": "scheduled_end_of_input", "completion_origin": "scheduled_packet_arrival",
        "asr_only": True, "promotion": False, "qualified": passed, "substitution": substitution,
        "inconclusive": inconclusive, "arms": arms, "comparisons": pairs,
        "exposure": {"previous_asr_panels": True, "gamma232_ssl": "all selected samples",
                     "gamma20_fit_overlapping_samples": 0, "gamma20_selection_overlapping_samples": 0,
                     "prior_speaker_or_recording_overlap_possible": True},
    }


def confirm(verified, pin, decision):
    require(verified["recomputed_from_packet_receipts"] is True and verified["inference"] is False
            and valid(pin) and verified["asr_sha256"] == pin and verified["qualified"] is decision,
            "D53 packet replay or digest")


def aggregate():
    from scripts import decode_d53 as trial

    require(digest(trial.PLAN) == IMPLEMENTATION and digest(trial.PROTOCOL) == PROTOCOL, "D53 registration")
    for stage in ("verify", "asr"):
        for name in ("receipt", "guard", "admission"):
            path = trial.OUTPUT / stage / (name + ".json")
            require(path.absolute() == path.resolve() and path.is_file(), "redirected evidence")
    verified = trial.result("verify")
    pin = digest(trial.OUTPUT / "asr/receipt.json")
    require(pin == ASR, "unpinned ASR receipt")
    data = trial.result("asr")
    screen = data["screen"]
    report = project(screen)
    confirm(verified, pin, report["qualified"])
    context = trial.protocol()["source"]
    require(report["exposure"] == screen["exposure"] == context["exposure"]
            and screen["license"] == context["license_url"] and screen["attribution"] == context["attribution"],
            "changed development exposure")
    wall = [count(t) for t in data["subprocess_ns"]]
    require(len(wall) == 8 and min(wall) > 0, "missing worker subprocess times")
    for arm, ns in zip((*ARMS, *reversed(ARMS)), wall, strict=True):
        row = report["arms"][arm]
        row["subprocess_wall_ns"] = row.get("subprocess_wall_ns", 0) + ns
    guard = read(trial.OUTPUT / "asr/guard.json")
    require(guard["receipt"] == pin and guard["status"] == "pass" and guard["empty_group"] is True, "ASR guard")
    return report | {
        "plan_sha256": IMPLEMENTATION, "protocol_sha256": PROTOCOL, "asr_sha256": pin, "causal_replay": True,
        "attribution": context["attribution"], "license": context["license_url"],
        "assets_ns": count(data["assets_ns"]), "guard_peak_bytes": count(guard["combined"]),
        "guard_elapsed_s": guard["elapsed"],
    }


def main():
    from scripts.decode_d53 import PLANS

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("action", choices=("export", "verify"))
    args = parser.parse_args()
    print(publish(PLANS / "summary.json", aggregate(), create=args.action == "export"))


if __name__ == "__main__":
    main()
