from __future__ import annotations

import json
from collections import Counter, defaultdict

from inkling_duplex.handoff import MIN_SAMPLES
from scripts.synthesis_first_audio_v6.score import stats
from scripts.synthesis_first_audio_v7.loop import BLOCK
from scripts.synthesis_first_audio_v8 import score as baseline
from scripts.synthesis_first_audio_v8.score import compare, intervals, metric, signal
from scripts.synthesis_first_audio_v8.traces import development

from .study import LOCK, ORDER, PLAN, RESULT, ROWS, WORKERS, fingerprint, prior, require_slot, validate_order, write

LIMITS = PLAN["gates"]


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def paired(pairs, key, clusters=None):
    by_process = {trial["pair"]: trial["pair"] for trial, _ in pairs}
    out = metric(pairs, key) | dict(delta_ci_ms=intervals(pairs, [key], by_process)[key])
    if clusters is not None:
        out.update(prompt_cluster_delta_ci_ms=intervals(pairs, [key], clusters)[key])
    return out


def short(row):
    return row["phrases"][0]["samples"] < MIN_SAMPLES


def head_delays(pairs, clusters=None):
    results = {}
    for name, is_short in (("short", True), ("long", False)):
        part = [(a, b) for a, b in pairs if short(a) == is_short]
        result = paired(part, "first_handoff_ms", clusters) if part else None
        if result:
            result["by_position"] = {
                str(i): metric(at, "first_handoff_ms")
                for i in range(4) if (at := [p for p in part if p[0]["position"] == i])
            }
        results[name] = result
    passed = all(v is not None and abs(v["mean_delta_ms"]) <= LIMITS["first_handoff_abs_mean_delta_ms"]
                 for v in results.values())
    return results | dict(passed=passed)


def wake_effect(pairs, clusters=None):
    matched = []
    all_short = []
    opportunities = Counter()
    rescues = []
    for trial, reference in pairs:
        for a, b in zip(trial["boundaries"], reference["boundaries"], strict=True):
            if a["index"] != b["index"]:
                raise ValueError("Mismatched phrase transitions")
            i = a["index"]
            pa, pb = trial["phrases"][i], reference["phrases"][i]
            item = pa | dict(pair=trial["pair"]), pb | dict(pair=reference["pair"])
            if short(trial):
                all_short.append(item)
            opportunities["trial"] += int(pa["opportunity"])
            opportunities["reference"] += int(pb["opportunity"])
            if not (pa["opportunity"] and pb["opportunity"]):
                continue
            matched.append(item)
            if b["stage"] == "consumer_wait" and b["gap_samples"] > 0:
                opportunities["reference_wait_gaps"] += 1
                if a["gap_samples"] < b["gap_samples"]:
                    rescues.append(dict(pair=trial["pair"], position=trial["position"], phrase=i,
                                        difference=a["gap_samples"] - b["gap_samples"]))
    wait = paired(matched, "wait_ms", clusters) if matched else None
    return dict(
        opportunities=dict(opportunities), matched=len(matched), wait_ms=wait,
        all_short_wait_ms=paired(all_short, "wait_ms", clusters) if all_short else None,
        enqueue_ms=paired(matched, "enqueue_ms", clusters) if matched else None,
        passed=bool(wait and wait["mean_delta_ms"] < 0), natural_rescue_observed=bool(rescues), rescues=rescues,
    )


def attribution(rows):
    edges = [e for row in rows for e in row["boundaries"]]
    misses = [m for e in edges for m in e["misses"]]
    by_stage = Counter()
    for event in misses:
        by_stage[event["stage"]] += event["missing"]
    return dict(
        boundaries=len(edges), stages=dict(Counter(e["stage"] for e in edges)),
        short_continuations=sum(short(r) * len(r["boundaries"]) for r in rows),
        gap_ticks=len(misses), missing_by_stage=dict(by_stage), missing=sum(by_stage.values()),
        missing_even_with_instant_handoff=sum(m["producer_shortfall"] for m in misses),
        missing_with_input_pending=sum(m["missing"] for m in misses if m["demand"]["input_waiting"]),
        scheduled_late_render=sum(e["scheduled_render_slack_ms"] < 0 for e in edges if e["demand"]),
        actual_late_render=sum(e["render_slack_ms"] < 0 for e in edges if e["demand"]),
        gaps=[dict(pair=r["pair"], case=r["case"], position=r["position"], phrase=e["index"],
                   stage=e["stage"], samples=e["gap_samples"], head=r["phrases"][0]["samples"],
                   render_slack_ms=e["render_slack_ms"], enqueue_slack_ms=e["enqueue_slack_ms"])
              for r in rows for e in r["boundaries"] if e["gap_samples"]],
    )


def cancellations(workers):
    modes = prior.PLAN["probes"]["cancellation"]["modes"]
    selected = PLAN["probes"]["after_all_turns_in_pairs"]
    events = []
    for worker in workers:
        expected = modes if worker["pair"] in selected else []
        if [item["mode"] for item in worker["interruptions"]] != expected:
            raise ValueError("V9 interruption order changed")
        events.extend(worker["interruptions"])
    verified = [
        e for e in events if e["in_c_run"] and e["muted"] and e["recovered"] and not e["stale"]
        and e["handed"] == (BLOCK if e["mode"] == "after_transfer" else 0)
    ]
    return dict(
        events=len(events), verified=len(verified), stale=sum(e["stale"] for e in events),
        call_ms=stats([e["call_ms"] for e in events]), released_ms=stats([e["released_ms"] for e in events]),
        passed=len(verified) == len(events) == LIMITS["native_cancels"],
    )


def audit(rows, workers, panel):
    prepared = [w if w["arm"] != "W" else w | dict(arm="I") for w in workers]
    core = baseline.audit(rows, prepared, panel)
    failures = defaultdict(list, core["failures"])
    reference = {row["case"]: signal(row) for row in read(prior.ROWS)}
    for row in rows:
        key = [row["id"], row["position"]]
        phrases = row["phrases"]
        edges = row["boundaries"]
        if signal(row) != reference[row["case"]]:
            failures["changed_from_v8"].append(key)
        if row["notifications_failed"] or (short(row) and phrases[0]["notified"]):
            failures["notification"].append(key)
        if any(not p["end_ms"] <= p["put_start_ms"] <= p["put_ms"] <= p["claim_ms"] <= p["ready_ms"]
               for p in phrases):
            failures["publication_clock"].append(key)
        if (len(edges) != len(phrases) - 1 or sum(e["gap_samples"] for e in edges) != row["gap_samples"]
                or sum(len(e["misses"]) for e in edges) != row["gap_ticks"]
                or any(m["stage"] not in PLAN["observations"]["stages"] for e in edges for m in e["misses"])):
            failures["unaccounted_gaps"].append(key)
    complete = all(w["completed"] == 4 and "failure" not in w for w in workers)
    return dict(
        passed=complete and not failures and core["cases"] == ORDER["cases"],
        complete=complete, cases=core["cases"], phrases=core["phrases"], failures=dict(failures),
        preclaim_short_notifications=sum(int(p["notified"]) for r in rows if short(r)
                                         for p in r["phrases"] if not p["prior_claims"]),
    )


def paired_gaps(comparisons):
    return all(
        comparisons[part]["added_gap_turns"] == 0 and
        comparisons[part]["totals"]["trial"]["gap_samples"] <= comparisons[part]["totals"]["reference"]["gap_samples"]
        for part in ("first", "steady")
    )


def report(rows, workers, panel):
    validate_order(rows, workers)
    controls = audit(rows, workers, panel)
    probes = cancellations(workers)
    index = {(r["pair"], r["position"], r["arm"]): r for r in rows}
    groups = {i: index[i, 0, "L"]["group"] for i in range(ORDER["cases"])}
    by_position = {"first": (0,), "steady": (1, 2), "phase": (3,)}
    contrasts = {}
    for trial, reference in ("WL", "WI", "IL"):
        pairs = {name: [(index[i, pos, trial], index[i, pos, reference]) for i in groups for pos in positions]
                 for name, positions in by_position.items()}
        contrasts[trial + reference] = {
            name: compare(part, name == "first", groups) for name, part in pairs.items()
        }
        if trial + reference == "WI":
            primary = pairs["first"] + pairs["steady"]
            handoff = head_delays(primary, groups)
            wake = wake_effect(primary, groups)
            phase = dict(handoff=head_delays(pairs["phase"], groups), wake=wake_effect(pairs["phase"], groups))
    causes = {
        arm: {name: attribution([r for r in rows if r["arm"] == arm and r["position"] in positions])
              for name, positions in by_position.items()}
        for arm in "LIW"
    }
    gates = baseline.criteria(contrasts["WL"]["first"], contrasts["WL"]["steady"])
    gates.update(
        audit=controls["passed"], interruptions=probes["passed"], first_handoff=handoff["passed"],
        matched_wait=wake["passed"], gaps_vs_prepared=paired_gaps(contrasts["WI"]),
    )
    return dict(
        development=True, promotion=False, live_device_or_decoder=None, independent_confirmation=None,
        statistical_equivalence=None, passed=all(gates.values()), criteria=gates, audit=controls, probes=probes,
        rows=len(rows), workers=len(workers), prompt_clusters=len(set(groups.values())),
        comparisons=contrasts, first_handoff=handoff, wake=wake, attribution=causes, phase=phase,
    )


def run():
    require_slot()
    result = report(read(ROWS), read(WORKERS), development())
    write(RESULT, result | dict(hashes={p.name: fingerprint(p) for p in (LOCK, WORKERS, ROWS)}))
    print("V9 results", json.dumps({k: result[k] for k in ("passed", "criteria", "audit", "probes")}), flush=True)
    print("V9 wake", json.dumps(result["wake"]), flush=True)
    for name in ("first", "steady"):
        print("V9", name, json.dumps(result["comparisons"]["WL"][name]["metrics"][baseline.LATENCY]), flush=True)


if __name__ == "__main__":
    run()
