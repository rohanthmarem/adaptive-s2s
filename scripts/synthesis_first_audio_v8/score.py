from __future__ import annotations

import json
import random
from collections import defaultdict
from statistics import fmean

from scripts.synthesis_first_audio_v6.score import quantile, stats
from scripts.synthesis_first_audio_v7.score import metric

from .guard import write
from .study import LOCK, ORDER, PLAN, RESULT, ROWS, WORKERS, fingerprint, require_slot, schedule, starts
from .traces import development, digest

LATENCY = "first_nonquiet_ms"
METRICS = (
    LATENCY, "first_content_ms", "first_ready_ms", "first_transfer_ms", "confirm_ms", "queue_ms", "dispatch_ms",
    "synthesis_ms", "active_ms", "full_handoff_ms", "render_ms", "cpu_ms", "idle_ms", "max_late_ms", "replay_late_ms",
)
SETUP = ("warm_ms", "setup_ms", "setup_cpu_ms", "cold_ms", "cold_cpu_ms", "cold_render_ms")
CONTRAST = PLAN["contrast"]
GATES = PLAN["gates"]


def validate_order(rows, workers):
    for observations, expected in ((rows, schedule()), (workers, list(starts()))):
        if len(observations) != len(expected) or any(
            any(row.get(k) != v for k, v in job.items()) for row, job in zip(observations, expected, strict=True)
        ):
            raise ValueError("V8 requires each registered turn and worker exactly once and in order")


def intervals(pairs, keys, cluster):
    groups = defaultdict(list)
    for trial, base in pairs:
        groups[cluster[trial["pair"]]].append([trial[key] - base[key] for key in keys])
    totals = [(len(values), [sum(col) for col in zip(*values, strict=True)]) for values in groups.values()]
    rng = random.Random(CONTRAST["seed"])
    samples = {k: [] for k in keys}
    for _ in range(CONTRAST["draws"]):
        picked = rng.choices(totals, k=len(totals))
        n = sum(count for count, _ in picked)
        for key, values in zip(keys, zip(*(row for _, row in picked), strict=True), strict=True):
            samples[key].append(sum(values) / n)
    return {k: [quantile(sorted(values), q) for q in CONTRAST["interval"]] for k, values in samples.items()}


def compare(pairs, first, by_prompt):
    keys = (LATENCY, "first_content_ms", "active_ms", "render_ms", "cpu_ms")
    if first:
        keys += ("setup_ms", "cold_ms", "cold_cpu_ms")
    metrics = {k: metric(pairs, k) for k in METRICS + (SETUP if first else ())}
    totals = {}
    for i, key in enumerate(("trial", "reference")):
        side = [p[i] for p in pairs]
        totals[key] = dict(
            missed=sum(x["missed_ticks"] for x in side), idle_missed=sum(x["idle_missed_ticks"] for x in side),
            gap_turns=sum(x["gap_samples"] > 0 for x in side), gap_samples=sum(x["gap_samples"] for x in side),
            gap_ticks=sum(x["gap_ticks"] for x in side),
        )
    return dict(
        pairs=len(pairs), metrics=metrics, totals=totals,
        added_gap_turns=sum(t["gap_samples"] > 0 and b["gap_samples"] == 0 for t, b in pairs),
        removed_gap_turns=sum(b["gap_samples"] > 0 and t["gap_samples"] == 0 for t, b in pairs),
        longer_gap_turns=sum(t["gap_samples"] > b["gap_samples"] for t, b in pairs),
        paired_delta_ms=intervals(pairs, keys, {p: p for p in by_prompt}),
        prompt_cluster_delta_ms=intervals(pairs, keys, by_prompt),
    )


def criteria(first, steady):
    a, b = first["metrics"], steady["metrics"]
    cap = GATES["max_steady_ratios"]
    return dict(
        first_saving=a[LATENCY]["mean_delta_ms"] <= -GATES["first_saving_ms"],
        first_uncertainty=first["paired_delta_ms"][LATENCY][1] < GATES["upper_mean_delta_below_ms"],
        first_tail=a[LATENCY]["p95_ratio"] <= GATES["max_first_p95_ratio"],
        total_cold=a["cold_ms"]["ratio"] <= GATES["max_cold_mean_ratio"],
        first_callbacks=first["totals"]["trial"]["missed"] <= GATES["max_first_missed_ticks"],
        steady_callbacks=(steady["totals"]["trial"]["missed"] - steady["totals"]["reference"]["missed"]
                          <= GATES["max_extra_steady_missed_ticks"]),
        steady_mean=b[LATENCY]["ratio"] <= cap["first_nonquiet_mean"],
        steady_tail=b[LATENCY]["p95_ratio"] <= cap["first_nonquiet_p95"],
        steady_render=b["render_ms"]["ratio"] <= cap["render_mean"],
        steady_cpu=b["cpu_ms"]["ratio"] <= cap["cpu_mean"],
        gap_turns=all(x["added_gap_turns"] <= GATES["max_extra_gap_turns"] for x in (first, steady)),
        gap_samples=all(x["totals"]["trial"]["gap_samples"] - x["totals"]["reference"]["gap_samples"]
                        <= GATES["max_extra_gap_samples"] for x in (first, steady)),
    )


def signal(row):
    fields = ("source", "voice", "style_speed", "engine_speed", "rate", "sha256", "samples", "content_index")
    phrases = tuple((p["text_sha256"], p["sha256"], p["samples"], p["source_s"]) for p in row["phrases"])
    return tuple(row[k] for k in fields), phrases


def audit(rows, workers, panel):
    signals = {}
    failures = defaultdict(list)
    for r in rows:
        w, case = workers[r["id"]], panel[r["case"]]
        key = [r["id"], r["position"]]
        main, warm, worker, scheduler = (w[k] for k in ("main", "warm_thread", "worker", "scheduler"))
        injected = w["arm"] == "I"
        phrases = r["phrases"]
        if (main in (scheduler, worker) or warm != (worker if injected else main)
                or (scheduler == worker) == injected or r["calls"] != len(phrases)
                or any(p["scheduler"] != scheduler or p["worker"] != worker for p in phrases)):
            failures["threads"].append(key)
        if (r["voice"] != PLAN["warm"]["voice"] or r["rate"] != ORDER["rate"]
                or r["style_speed"] != case.case["speed"] or r["source"] != digest(case.case["id"])
                or r["group"] != digest(case.case["group"]) or r["source_s"] != case.case["total_s"]
                or r["content_index"] != case.content or r["samples"] != sum(p["samples"] for p in phrases)
                or tuple(p["text_sha256"] for p in phrases) != tuple(map(digest, case.phrases))
                or tuple(p["source_s"] for p in phrases) != case.confirmed):
            failures["content"].append(key)
        audio = signal(r)
        if signals.setdefault(r["case"], audio) != audio:
            failures["pcm_or_controls"].append(key)
        if (not 0 < r["first_ready_ms"] <= r["first_transfer_ms"] <= r[LATENCY] <= r["first_content_ms"]
                or r["cpu_ms"] <= 0 or r["render_ms"] < phrases[-1]["end_ms"]
                or r["render_ms"] + 0.5 < r["stream_start_ms"] + 1000 * r["source_s"]
                or any(not 0 <= p["confirm_ms"] <= p["start_ms"] <= p["inner_ms"] <= p["end_ms"] <= p["ready_ms"]
                       for p in phrases)
                or any(x["end_ms"] > y["start_ms"] for x, y in zip(phrases, phrases[1:]))
                or (not r["position"] and r["cold_ms"] < r["setup_ms"] + r[LATENCY])):
            failures["clocks"].append(key)
    complete = all(w["completed"] == len(ORDER["positions"]) and "failure" not in w for w in workers)
    return dict(complete=complete, cases=len(signals), phrases=sum(len(r["phrases"]) for r in rows),
                failures=dict(failures), passed=complete and not failures and len(signals) == ORDER["cases"])


def attribution(pairs):
    def fields(item):
        render = item["render"]
        return render["inclusive_ms"] | dict(
            render=render["ms"], cpu=render["cpu_ms"], combined=item["combined_ms"],
            prime=item["prime"]["ms"] if item["prime"] else 0.0,
            combined_cpu=render["cpu_ms"] + (item["prime"]["cpu_ms"] if item["prime"] else 0.0),
            other=render["ms"] - render["inclusive_ms"]["tokenizer"] - render["inclusive_ms"]["onnxruntime"],
        )

    sides = [(fields(a), fields(b)) for a, b in pairs]
    return dict(
        pairs=len(pairs), contrast="tokenizer_only_minus_unprimed", includes_profiler=True,
        means_ms={k: dict(
            primed=fmean(t[k] for t, _ in sides), unprimed=fmean(b[k] for _, b in sides),
            delta=fmean(t[k] - b[k] for t, b in sides),
        ) for k in sides[0][0]},
        backend_constructions={
            "primed_render": sum(t["render"]["calls"]["espeak_backend"] for t, _ in pairs),
            "prime": sum(t["prime"]["calls"]["espeak_backend"] for t, _ in pairs),
            "unprimed_render": sum(b["render"]["calls"]["espeak_backend"] for _, b in pairs),
        },
        render_delta_ms=stats([a["render"] - b["render"] for a, b in sides]),
        faster=sum(a["render"] < b["render"] for a, b in sides),
        identical=sum(a["sha256"] == b["sha256"] and a["samples"] == b["samples"] > 0 for a, b in pairs),
    )


def probes(workers):
    config = PLAN["probes"]
    pairs, events = [], []
    for w in workers:
        selected = w["pair"] in config["after_all_timed_turns_in_pairs"]
        expected = config["cancellation"]["modes"] if selected else []
        if [e["mode"] for e in w["interruptions"]] != expected:
            raise ValueError("Unexpected V8 interruptions")
        events.extend(w["interruptions"])
        reverse = (w["pair"] // 9 + int(w["arm"] == "I")) % 2
        modes = config["attribution"]["modes"][::-1 if reverse else 1] if selected else []
        if [e["mode"] for e in w["attribution"]] != modes:
            raise ValueError("Unexpected attribution order")
        if selected:
            modes = {p["mode"]: p for p in w["attribution"]}
            pairs.append((modes["tokenizer_only"], modes["unprimed"]))
    verified = sum(e["in_c_run"] and e["muted"] and e["recovered"] and not e["stale"] for e in events)
    mechanism = attribution(pairs)
    return dict(
        attribution=mechanism, cancellations=len(events), verified=verified, stale=sum(e["stale"] for e in events),
        cancel_call_ms=stats([e["call_ms"] for e in events]), released_ms=stats([e["released_ms"] for e in events]),
        passed=(verified == len(events) == config["cancellation"]["total"]
                and mechanism["identical"] == len(pairs) == config["attribution"]["pairs"]),
    )


def report(rows, workers, panel):
    validate_order(rows, workers)
    checks = audit(rows, workers, panel)
    diagnostics = probes(workers)
    index = {(r["pair"], r["position"], r["arm"]): r for r in rows}
    groups = {i: index[i, 0, CONTRAST["reference"]]["group"] for i in range(ORDER["cases"])}
    matched = [(index[i, j, CONTRAST["trial"]], index[i, j, CONTRAST["reference"]])
               for i in groups for j in range(len(ORDER["positions"]))]
    first = compare([p for p in matched if not p[0]["position"]], True, groups)
    steady = compare([p for p in matched if p[0]["position"]], False, groups)
    gates = criteria(first, steady)
    return dict(
        rows=len(rows), workers=len(workers), prompt_clusters=len(set(groups.values())),
        first=first, steady=steady, audit=checks, probes=diagnostics, criteria=gates,
        passed=checks["passed"] and diagnostics["passed"] and all(gates.values()),
        development=True, promotion=False, statistical_equivalence=None, live_device_or_decoder=None,
    )


def run():
    require_slot()

    def read(path):
        return [json.loads(line) for line in path.read_bytes().splitlines()]

    result = report(read(ROWS), read(WORKERS), development())
    write(RESULT, result | dict(hashes={p.name: fingerprint(p) for p in (LOCK, WORKERS, ROWS)}))
    print("V8 results", json.dumps({k: result[k] for k in ("passed", "criteria", "audit", "probes")}), flush=True)
    for group in ("first", "steady"):
        print("V8", group, json.dumps(result[group]["metrics"][LATENCY]), flush=True)


if __name__ == "__main__":
    run()
