from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from math import ceil, floor, log10
from statistics import fmean, median

from .guard import write
from .study import LOCK, OUTPUT, PLAN, RESULT, ROWS, fingerprint, require_slot, schedule

TIMES = ("first_ready_ms", "first_transfer_ms", "first_nonquiet_ms", "render_ms", "cpu_ms", "max_late_ms")
PRIMARY = "first_nonquiet_ms"
LIMITS = PLAN["gates"]


def compare_audio(reference, trial):
    import numpy as np

    checks = PLAN["quality"]
    if (reference.shape != trial.shape or not reference.size or reference.ndim != 1
            or not np.isfinite(reference).all() or not np.isfinite(trial).all()):
        return {"pass": False, "reason": "invalid_or_mismatched_samples"}
    a, b = reference.astype("d"), trial.astype("d")
    edges = [np.flatnonzero(np.abs(x) >= checks["edge_peak"]) for x in (a, b)]
    if any(indices.size == 0 for indices in edges):
        return {"pass": False, "reason": "no_edge"}
    shift = max(abs(int(edges[0][i]) - int(edges[1][i])) for i in (0, -1))
    extra = int(np.sum(np.abs(b) > 1) - np.sum(np.abs(a) > 1))
    noise = float(np.sum((a - b) ** 2))
    snr = 10 * log10(float(np.sum(a * a)) / noise) if noise else None
    passed = (shift <= checks["max_edge_shift_samples"] and extra <= checks["additional_overrange"]
              and (snr is None or snr >= checks["minimum_snr_db"]))
    return {"pass": passed, "shift": shift, "snr_db": snr, "additional_overrange": extra,
            "exact": reference.tobytes() == trial.tobytes()}


def stats(values):
    ordered = sorted(values)
    return dict(mean=fmean(values), median=median(values), p95=ordered[ceil(0.95 * len(values)) - 1],
                max=ordered[-1], n=len(ordered))


def quantile(ordered, q):
    i = (len(ordered) - 1) * q / 100
    a, b = floor(i), ceil(i)
    return ordered[a] + (ordered[b] - ordered[a]) * (i - a)


def confidence(pairs):
    settings = PLAN["contrasts"]
    rng = random.Random(settings["seed"])
    cases = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    for trial, baseline in pairs:
        sums = cases[trial["kind"]][trial["case"]]
        sums[0] += trial[PRIMARY]
        sums[1] += baseline[PRIMARY]
    strata = [list(trials.values()) for trials in cases.values()]
    ratios = []
    for _ in range(settings["draws"]):
        draws = [item for group in strata for item in rng.choices(group, k=len(group))]
        trial, control = zip(*draws, strict=True)
        ratios.append(sum(trial) / sum(control))
    ratios.sort()
    return [quantile(ratios, q) for q in settings["interval"]]


def compare(pairs):
    summary = {}
    for name in TIMES:
        trial, reference = zip(*((t[name], r[name]) for t, r in pairs), strict=True)
        a, b = stats(trial), stats(reference)
        diffs = [x - y for x, y in zip(trial, reference, strict=True)]
        summary[name] = dict(trial=a, reference=b, difference_ms=stats(diffs),
                             faster=sum(d < 0 for d in diffs),
                             ratio=a["mean"] / b["mean"] if b["mean"] else None,
                             p95_ratio=a["p95"] / b["p95"] if b["p95"] else None)
    return summary


def contrast(index, trial, reference):
    pairs = [(row, index[i, repeat, reference]) for (i, repeat, arm), row in index.items() if arm == trial]
    overall = compare(pairs)
    strata = {kind: compare([p for p in pairs if p[0]["kind"] == kind])
              for kind in ("single", "multi", "control")}
    first = overall[PRIMARY]
    first["ratio_95"] = confidence(pairs)
    gates = dict(
        point=first["ratio"] <= LIMITS["first_nonquiet_ratio_max"],
        uncertainty=first["ratio_95"][1] < LIMITS["first_nonquiet_interval_upper_below"],
        tail=first["p95_ratio"] <= LIMITS["first_nonquiet_p95_ratio_max"],
        strata=all(v[PRIMARY]["ratio"] <= LIMITS["first_nonquiet_stratum_ratio_max"] for v in strata.values()),
        cpu=overall["cpu_ms"]["ratio"] <= LIMITS["cpu_ratio_max"],
        full=overall["render_ms"]["ratio"] <= LIMITS["full_render_ratio_max"],
    )
    return dict(trial=trial, reference=reference, overall=overall, strata=strata,
                gates=gates, timing_passed=all(gates.values()))


def audit(index):
    import numpy as np

    comparisons = []
    for i in range(len(PLAN["fixtures"])):
        audio = []
        for arm in ("A", "C"):
            data = np.fromfile(OUTPUT / f"{i}-{arm}.f32", dtype=np.float32)
            if hashlib.sha256(memoryview(data)).hexdigest() != index[i, 0, arm]["sha256"]:
                raise ValueError("Wave and measurement differ")
            audio.append(data)
        comparisons.append(dict(case=i, **compare_audio(*audio)))
    return comparisons


def verified_index(rows):
    reserved = list(schedule())
    if len(rows) != len(reserved) or any(any(row[k] != v for k, v in job.items())
                                         for job, row in zip(reserved, rows, strict=True)):
        raise ValueError("Missing, repeated or reordered reservation")
    return {(r["case"], r["repeat"], r["arm"]): r for r in rows}


def readout(index, evidence, waves):
    summaries = {}
    for arm in PLAN["arms"]:
        group = [r for r in index.values() if r["arm"] == arm]
        baseline = "A" if arm in "AB" else "C"
        summaries[arm] = dict(
            n=len(group), early=sum(r["early"] for r in group),
            bad_order=sum(not (0 < r["first_ready_ms"] <= r["first_transfer_ms"] <= r[PRIMARY]
                                and r["first_ready_ms"] <= r["render_ms"]) for r in group),
            expected_early=sum(r["kind"] == "multi" and arm in "BD" for r in group),
            unexpected=sum(r["early"] != (r["kind"] == "multi" and arm in "BD") for r in group),
            stalls=sum(r["stalls"] for r in group), missed_ticks=sum(r["missed_ticks"] for r in group),
            unequal=sum(r["sha256"] != index[r["case"], 0, baseline]["sha256"] for r in group),
            input_drift=sum(any(r[k] != index[r["case"], 0, "A"][k] for k in ("kind", "voice", "style_speed", "engine_speed"))
                            for r in group),
        )
    contrasts = {k: contrast(index, *arms) for k, arms in PLAN["contrasts"].items() if isinstance(arms, list) and k != "interval"}
    events = {(job["id"], e["mode"]): e["verified"] for job in evidence for e in job["interruptions"]}
    blocks = {(arm, i) for i, arms in enumerate(PLAN["order"]["backend"]) for arm in arms}
    probes = {(arm, mode) for mode in PLAN["cancellation"]["probes"] for arm in "AC"}
    backend = dict(
        complete=len(evidence) == len(blocks) and {(job["id"], job["repeat"]) for job in evidence} == blocks,
        resolved=all(not job["fallback"] and job["backend"] == ("accelerate" if job["id"] == "A" else "fourier")
                     for job in evidence),
        waves=[w["case"] for w in waves] == list(range(len(PLAN["fixtures"]))) and all(w["pass"] for w in waves),
        controls=all(not any(summaries[arm][k] for k in ("unexpected", "stalls", "unequal", "input_drift", "bad_order"))
                     for arm in "AC"),
        first_cancel=all(events.get((arm, "during_first")) for arm in "AC"),
    )
    incremental = dict(
        controls=all(not any(summaries[arm][k] for k in ("unexpected", "stalls", "unequal", "input_drift", "bad_order"))
                     for arm in "BD"),
        interruptions=(set(events) == probes and all(events.values())
                       and sum(len(job["interruptions"]) for job in evidence) == len(probes)),
        multi_gain=contrasts["within_fourier"]["strata"]["multi"][PRIMARY]["difference_ms"]["mean"] <= -64,
    )
    backend_passed = all(backend.values()) and all(contrasts["backend_only"]["gates"].values())
    combined_passed = all(backend.values()) and all(incremental.values()) and all(contrasts["primary"]["gates"].values())
    return dict(
        arms=summaries, comparisons=contrasts, checks=dict(backend=backend, incremental=incremental),
        cold={arm: stats([job["cold_ms"] for job in evidence if job["id"] == arm]) for arm in ("A", "C")},
        evidence=evidence, waveform=waves, backend_passed=backend_passed, combined_passed=combined_passed,
        promotion=False, device_latency=None, lexical_latency=None, human_word_ends=None, listener_quality=None,
        end_to_end_live_gain=None, users_or_private_audio=0,
    )


def run():
    require_slot()
    rows = [json.loads(line) for line in ROWS.read_bytes().splitlines()]
    evidence = [
        json.loads((OUTPUT / f"{repeat}-{arm}.json").read_bytes()) | dict(id=arm, repeat=repeat)
        for repeat, backends in enumerate(PLAN["order"]["backend"]) for arm in backends
    ]
    index = verified_index(rows)
    report = readout(index, evidence, audit(index))
    write(RESULT, report | dict(lock=fingerprint(LOCK), rows=fingerprint(ROWS)))
    print(json.dumps(dict(
        arms=report["arms"], checks=report["checks"], backend=report["backend_passed"],
        combined=report["combined_passed"],
        first={k: v["overall"][PRIMARY] for k, v in report["comparisons"].items()},
    )), flush=True)


if __name__ == "__main__":
    run()
