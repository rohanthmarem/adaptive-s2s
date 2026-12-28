from __future__ import annotations

import json
from collections import defaultdict

from scripts.synthesis_first_audio_v8 import score as baseline
from scripts.synthesis_first_audio_v8.score import compare, signal
from scripts.synthesis_first_audio_v8.traces import development
from scripts.synthesis_first_audio_v9.score import (
    attribution, cancellations, head_delays, paired_gaps, read, short, wake_effect,
)

from .study import (
    CONFIG, DESIGN, LOCK, PLAN, REGISTRATION, RESULT, ROWS, WORKERS, cohort, fingerprint, jobs,
    original, prior, require_slot, starts, validate, write,
)


class ById:
    def __init__(self, workers):
        self.data = {worker["id"]: worker for worker in workers}

    def __getitem__(self, worker_id):
        return self.data[worker_id]

    def __iter__(self):
        return iter(self.data.values())


def audit(rows, workers, panel, expected_cases):
    prepared = [w if w["arm"] != "W" else w | dict(arm="I") for w in workers]
    core = baseline.audit(rows, ById(prepared), panel)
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
        passed=complete and not failures and core["cases"] == expected_cases,
        complete=complete, cases=core["cases"], phrases=core["phrases"], failures=dict(failures),
        preclaim_short_notifications=sum(int(p["notified"]) for r in rows if short(r)
                                         for p in r["phrases"] if not p["prior_claims"]),
    )


def report(name, rows, workers, panel):
    specification = DESIGN[name]
    first_pair, last_pair = specification["pairs_inclusive"]
    planned = cohort(name)
    schedule = jobs(planned)
    validate(workers, planned)
    validate(rows, schedule)
    counts = dict(
        workers=len(workers), turns=len(rows), triplets=last_pair - first_pair + 1,
        first=sum(r["position"] == 0 for r in rows), steady=sum(r["position"] in (1, 2) for r in rows),
        phase=sum(r["position"] == 3 for r in rows),
    )
    if any(specification[key] != value for key, value in counts.items()):
        raise ValueError("Incomplete cohort")
    controls = audit(rows, workers, panel, len({job["case"] for job in schedule}))
    probes = cancellations(workers)
    probes["full_36_verified"] = probes.pop("passed")
    probes["expected"] = specification["cancellations"]
    probes["cohort_verified"] = probes["expected"] == probes["verified"] == probes["events"] and probes["stale"] == 0
    index = {(r["pair"], r["position"], r["arm"]): r for r in rows}
    groups = {i: index[i, 0, "L"]["group"] for i in range(first_pair, last_pair + 1)}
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
        audit=controls["passed"], interruptions=probes["cohort_verified"], first_handoff=handoff["passed"],
        matched_wait=wake["passed"], gaps_vs_prepared=paired_gaps(contrasts["WI"]),
    )
    return dict(
        name=name, exploratory=True, promotion=False, registered_pass=False, counts=counts,
        ids=[workers[0]["id"], workers[-1]["id"]], prompt_clusters=len(set(groups.values())),
        comparisons=contrasts, first_handoff=handoff, wake=wake, attribution=causes, phase=phase,
        criteria=gates, audit=controls, probes=probes,
    )


def summary(result):
    primary = result["comparisons"]["WL"]
    keys = (baseline.LATENCY, "first_content_ms", "cpu_ms", "render_ms")
    return dict(
        counts=result["counts"], criteria=result["criteria"], audit=result["audit"], probes=result["probes"],
        first={k: primary["first"]["metrics"][k]["mean_delta_ms"] for k in keys},
        steady={k: primary["steady"]["metrics"][k]["mean_delta_ms"] for k in keys},
        gaps={a: {p: result["attribution"][a][p]["missing"] for p in ("first", "steady", "phase")} for a in "LIW"},
        matched=result["wake"]["matched"], rescue=result["wake"]["natural_rescue_observed"],
    )


def run():
    require_slot()
    rows, workers = read(ROWS), read(WORKERS)
    pending = cohort("continuation")
    validate(rows, jobs(pending))
    validate(workers, pending)
    if any(w.get("failure") or w["completed"] != 4 for w in workers):
        raise ValueError("Do not score a halted continuation")
    earlier_rows, earlier_workers = read(original.ROWS), read(original.WORKERS)
    validate(earlier_rows, original.schedule()[:45])
    validate(earlier_workers, list(starts())[:11])
    if len(earlier_rows[36:]) != 9 or any(r["pair"] != 3 for r in earlier_rows[36:]):
        raise ValueError("Interrupted cohort changed")
    traces = development()
    results = dict(
        continuation=report("continuation", rows, workers, traces),
        completed_original=report("completed_original", earlier_rows[:36], earlier_workers[:9], traces),
    )
    receipt = dict(
        exploratory=True, original_pass=False, original_failure=CONFIG["original"], promotion=False,
        statistical_equivalence=None, independent_confirmation=None, live_device_or_decoder=None, pooled=False,
        interrupted_original=DESIGN["interrupted_original"],
        cohorts=results, hashes={p.name: fingerprint(p) for p in (REGISTRATION, LOCK, ROWS, WORKERS)},
        original_hashes={p.name: fingerprint(p) for p in (original.LOCK, original.ROWS, original.WORKERS)},
    )
    write(RESULT, receipt)
    for name, outcomes in results.items():
        print("V9 exploratory", name, json.dumps(summary(outcomes)), flush=True)


if __name__ == "__main__":
    run()
