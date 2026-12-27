from __future__ import annotations

import json
import math
from statistics import median

from scripts.synthesis_fast.study import checksum
from scripts.synthesis_margin import metrics
from scripts.synthesis_margin import score as parent
from scripts.synthesis_margin.cases import DEV
from scripts.synthesis_margin.render import recognize

from .study import ARMS, CLOCKS, DILATIONS, NAMES, RULES, ratios, schedule, seal


def read(folder, name):
    return json.loads((folder / name / "record.json").read_text())


def account(records):
    setup = [x["setup"] for x in records]
    packs = [x["preparation"] for x in records]
    return dict(
        processes=len(records), max_worker_rss_mib=max(x["max_rss_mib"] for x in records),
        max_threads={k: max(x["threads"][k] for x in records) for k in records[0]["threads"]},
        median_setup={k: median(x[k] for x in setup) for k in CLOCKS},
        median_prepacking={k: median(x[k] for x in packs) for k in CLOCKS},
        packed_bytes=max(x["packed_bytes"] for x in packs),
    )


def ledger(folder):
    warm, cold, observed = [], [], {}
    per_arm = {arm: [] for arm in ARMS}
    for block in schedule():
        results = {}
        for arm in block.arms:
            row = read(folder, parent.block_name(block.repeat, block.group, arm))
            per_arm[arm].append(row)
            results[arm] = row
        for kind, positions, destination in (("warm", block.positions, warm), ("cold", (block.cold,), cold)):
            for position in positions:
                items = {a: r["warm"][str(position)] if kind == "warm" else r["cold"] for a, r in results.items()}
                reference = items["accelerate"]["audit"]
                if items["fused"]["audit"] != reference:
                    raise ValueError("Accelerate and prior fused control differ")
                for arm, item in items.items():
                    audit = item["audit"]
                    key = arm, block.group, position
                    if observed.setdefault(key, audit) != audit:
                        raise ValueError("Cold/steady PCM is nonrepeatable")
                    if audit["input_sha256"] != reference["input_sha256"] or audit["engine_speed"] != reference["engine_speed"]:
                        raise ValueError("Voice, tokens or speed changed")
                    if any(x["head"] or x["tail"] or x["fallback"] for x in audit["events"]):
                        raise ValueError("Compaction is prohibited")
                destination.append(dict(group=block.group, position=position, repeat=block.repeat, arms=block.arms, metrics=items))
    if len(warm) != 90 or len(cold) != 30 or len(observed) != 60:
        raise ValueError("Incomplete development panel")
    summary = {key: account(rows) | parent.accounting(warm, cold, key) for key, rows in per_arm.items()}
    return warm, cold, observed, summary


def summarize_profiles(directory, observed=None):
    inputs = {"candidate": [], "direct": []}
    for i, arm in enumerate(RULES["profile"]["order"]):
        result = read(directory, f"profile-{i}")
        if observed is not None:
            reference = "whole" if arm == "direct" else "candidate"
            for g, group in enumerate(DEV):
                for position in range(len(group)):
                    expected = observed[reference, g, position]["returned_sha256"]
                    if result["hashes"][f"{g}-{position}"] != expected:
                        raise ValueError("Profiling and timed output differ")
        inputs[arm].append(result)
    widths = [[x["length"] for x in r["calls"]] for rows in inputs.values() for r in rows]
    if len(widths[0]) != 22 or any(item != widths[0] for item in widths):
        raise ValueError("Different input shapes in layer comparison")
    panel = {}
    for name, rows in inputs.items():
        layers = [x for r in rows for x in r["kernels"]]
        calls = [x for r in rows for x in r["calls"]]

        def total(group):
            return dict(
                measured=sum(x["calls"] for x in group),
                transformed=sum(x["transformed"] for x in group),
                positions=sum(x["samples"] for x in group),
                timing={stage: {k: sum(x["timing"][stage][k] for x in group) for k in CLOCKS} for stage in NAMES},
            )

        overall = total(layers)
        time = {k: sum(x["runtime"][k] for x in calls) for k in CLOCKS}
        if overall["measured"] != 528 or any(not overall["timing"]["operator"][k] for k in CLOCKS):
            raise ValueError("Missing instrumented operator measurements")
        overall["vocoder"] = time
        overall["fraction_of_vocoder"] = ratios(time, overall["timing"]["operator"])
        overall["per_layer"] = {str(i): total([x for x in layers if x["layer"] == i]) for i in range(12)}
        overall["per_dilation"] = {str(d): total([x for x in layers if x["dilation"] == d]) for d in DILATIONS}
        by_length = {}
        for length in sorted(set(widths[0])):
            samples = [x for call in calls if call["length"] == length for x in call["layers"]]
            by_length[str(length)] = dict(layers=len(samples), transformed=sum(x["transformed"] for x in samples),
                                         **{k: sum(x["timing"]["operator"][k] for x in samples) for k in CLOCKS})
        overall["by_length"] = by_length
        panel[name] = overall
    compared = ratios(*(panel[key]["timing"]["operator"] for key in ("direct", "candidate")))
    return dict(
        profiles=panel, operator_ratio=compared,
        diagnostic_improvement=all(x < 1 for x in compared.values()),
        ratio_by_dilation={str(d): ratios(*(panel[key]["per_dilation"][str(d)]["timing"]["operator"]
                                          for key in ("direct", "candidate"))) for d in DILATIONS},
    )


def compare_audio(directory, observed):
    import numpy as np
    from kokoro_onnx.trim import trim

    def retrieve(key):
        return parent.unique_pcm(directory, key, observed[key])

    voices = {}
    scores = {"whole": [], "candidate": []}
    gaps = {key: [] for key in scores}
    changes = {key: 0 for key in scores}
    snr = []
    exact = 0
    for group, turns in enumerate(DEV):
        for position in range(len(turns)):
            records = {}
            for arm in ("accelerate", "whole", "candidate"):
                key = arm, group, position
                output, raw, path = retrieve(key)
                voices.setdefault(observed[key]["returned_sha256"], path)
                records[arm] = dict(output=output, raw=raw, audit=observed[key])
            control = records["accelerate"]
            gap = metrics.quiet_ms(control["output"])
            for arm in scores:
                current = records[arm]
                changes[arm] += int(control["audit"]["sizes"] != current["audit"]["sizes"])
                gaps[arm].append(max(0, metrics.quiet_ms(current["output"]) - gap))
                for before, after, event in zip(control["raw"], current["raw"], current["audit"]["events"], strict=True):
                    scores[arm].append(metrics.drift(before, after, event))
                    original_interval = trim(before)[1]
                    trial_interval = trim(after)[1]
                    changes[arm] += int(original_interval[1] - original_interval[0] != trial_interval[1] - trial_interval[0])
            for base, trial in zip(records["whole"]["raw"], records["candidate"]["raw"], strict=True):
                if base.shape != trial.shape:
                    raise ValueError("Lost raw sample positions")
                error = np.sum((base.astype("d") - trial)**2)
                if error:
                    snr.append(10 * math.log10(float(np.sum(base.astype("d")**2)) / float(error)))
                else:
                    exact += 1
    summary = {arm: metrics.summary(rows) | dict(
        changed_sizes=changes[arm], p95_added_pause_ms=metrics.p95(gaps[arm]),
    ) for arm, rows in scores.items()}
    summary["candidate"].update(minimum_finite_snr_vs_whole_db=min(snr, default=None), exact_vs_whole=exact)
    return summary, voices


def quality_failures(acoustic, transcript, cancellation, baseline):
    for key in ("max_interrupt_ms", "stale_samples", "changed_recoveries"):
        acoustic[key] = cancellation[key]
    acoustic["max_interrupt_overhead_ms"] = cancellation["max_interrupt_ms"] - baseline["max_interrupt_ms"]
    failures = metrics.passes("development", acoustic, transcript)
    if acoustic["cases"] != 22 or transcript["words"] != 129 or transcript["edge_words"] != 44:
        raise ValueError("Lost observations in quality checks")
    if acoustic["changed_sizes"]:
        failures.append("changed_sizes")
    for key in ("minimum_finite_snr_db", "minimum_finite_snr_vs_whole_db"):
        value = acoustic.get(key)
        if value is not None and value < RULES["evaluation"]["minimum_raw_snr_db"]:
            failures.append(key)
    return failures


def time_failures(comparisons):
    failed = parent.timing_passes({name: comparisons[name] for name in ("accelerate", "fused")})
    for key in ("first_ms", "cpu_ms"):
        if comparisons["whole"]["timings"][key]["ratio"] >= 1:
            failed.append(f"whole.{key}")
    return failed


def score(work, job):
    directory = work / "panel"
    if seal(directory, job["identity"]) != job["seal"]:
        raise ValueError("Unsealed timing records")
    warm, cold, observed, costs = ledger(directory)
    profiles = summarize_profiles(work, observed)
    wave, voices = compare_audio(directory, observed)
    print("Compared all full-length raw outputs, starting ASR", len(voices), flush=True)
    heard = recognize([(path, key) for key, path in sorted(voices.items())])
    asr = parent.word_scores("development", ("whole", "candidate"), observed, heard)
    cancel = parent.cancellations(directory, ARMS)
    quality = {arm: quality_failures(wave[arm], asr[arm], cancel[arm], cancel["accelerate"]) for arm in wave}
    candidate = {reference: parent.paired(warm, cold, reference, "candidate") for reference in ARMS[:-1]}
    failures = time_failures(candidate)
    if not profiles["diagnostic_improvement"]:
        failures.append("real_operator_cost")
    if not job["identity"]["eligible"]:
        failures.append("no_route")
    controls_ok = all(not (cancel[a]["stale_samples"] or cancel[a]["changed_recoveries"]) for a in ARMS[:-1])
    passes = controls_ok and not failures and not any(quality.values())
    return dict(
        development_gates_passed=passes, controls_ok=controls_ok, time_failures=failures, quality_failures=quality,
        per_arm=costs, candidate=candidate, whole_vs_accelerate=parent.paired(warm, cold, "accelerate", "whole"),
        wave=wave, asr=asr, distinct_asr_calls=len(heard), cancel=cancel, instrumentation=profiles,
        engine_speed=sorted({x["engine_speed"] for x in observed.values()}),
        reference_output_sha256=checksum([x["metrics"]["accelerate"]["audit"]["returned_sha256"] for x in warm]),
    )
