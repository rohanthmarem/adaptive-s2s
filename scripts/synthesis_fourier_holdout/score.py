from __future__ import annotations

import math
from collections import Counter
from statistics import median

from scripts.synthesis_fast.study import checksum
from scripts.synthesis_fourier import score as frozen
from scripts.synthesis_fourier.study import dispatch
from scripts.synthesis_margin import metrics
from scripts.synthesis_margin import score as parent
from scripts.synthesis_margin.cases import DELAYS_MS, STRATA
from scripts.synthesis_margin.plan import ASR_LIMITS, WAVE_LIMITS
from scripts.synthesis_margin.render import recognize

from . import timing
from .study import ARMS, HELD, RULES, THRESHOLDS, schedule, seal

PAIRS = {
    "whole_vs_accelerate": ("accelerate", "whole"),
    "candidate_vs_accelerate": ("accelerate", "candidate"),
    "candidate_vs_whole": ("whole", "candidate"),
}
CANCEL_LIMITS = ("stale_samples", "changed_recoveries", "max_interrupt_ms", "max_interrupt_overhead_ms")


def ledger(directory):
    warm, cold, observed = [], [], {}
    measured = {name: [] for name in ARMS}
    for block in schedule():
        records = {}
        for arm in block.arms:
            row = frozen.read(directory, parent.block_name(block.repeat, block.group, arm))
            records[arm] = row
            measured[arm].append(row)
        for kind, positions, target in (("cold", (block.cold,), cold), ("warm", block.positions, warm)):
            for index in positions:
                items = {a: r["warm"][str(index)] if kind == "warm" else r["cold"] for a, r in records.items()}
                reference = items["accelerate"]["audit"]
                if items["fused"]["audit"] != reference:
                    raise ValueError("Accelerate and fused control are no longer identical")
                for arm, item in items.items():
                    audit = item["audit"]
                    key = arm, block.group, index
                    if observed.setdefault(key, audit) != audit:
                        raise ValueError("Nonrepeatable cold or steady rendering")
                    if any(audit[k] != reference[k] for k in ("input_sha256", "engine_speed")):
                        raise ValueError("Different text, calibrated speed, voice, or model inputs")
                    if arm in ("whole", "candidate") and len(audit["events"]) != len(audit["raw_sha256"]):
                        raise ValueError("Missing vocoder output")
                    if any(x["head"] or x["tail"] or x["fallback"] for x in audit["events"]):
                        raise ValueError("Unregistered compaction or fallback")
                target.append(dict(group=block.group, position=index, repeat=block.repeat, arms=block.arms, metrics=items))
    fixed = RULES["cohort"]
    if (len(warm) != fixed["steady_per_arm"] or len(cold) != fixed["cold_per_arm"]
            or len(observed) != fixed["replies"] * len(ARMS)):
        raise ValueError("Incomplete held cohort")
    costs = {arm: frozen.account(records) | parent.accounting(warm, cold, arm) for arm, records in measured.items()}
    return warm, cold, observed, costs


def routes(observed):
    counts = {}
    for position, label in enumerate(STRATA):
        lengths = [e["frames"] * 60 + 1 for g in range(len(HELD))
                   for e in observed["candidate", g, position]["events"]]
        counts[label] = dict(
            calls=len(lengths), minimum_width=min(lengths), maximum_width=max(lengths),
            direct_calls_by_dilation={d: sum(not dispatch(n, threshold) for n in lengths)
                                      for d, threshold in THRESHOLDS.items()},
            widths=dict(sorted(Counter(lengths).items())),
        )
    return dict(basis="derived_from_observed_model_frames_and_frozen_dispatch_no_profile_timer", strata=counts)


def summarize_interruptions(events):
    modes = RULES["cancellation"]["modes"]
    expected = [(kind, delay) for kind in modes for delay in DELAYS_MS]
    if [(x["mode"], x["delay_ms"]) for x in events] != expected:
        raise ValueError("Incomplete or reordered interruption series")
    summaries = {}
    for mode in modes:
        rows = [x for x in events if x["mode"] == mode]
        idle = [x["idle_ms"] for x in rows if x["idle_ms"] is not None]
        fresh = [x["replacement_ms"] for x in rows if x["replacement_ms"] is not None]
        summaries[mode] = dict(
            trials=len(rows), active=sum(x["active"] for x in rows),
            bad_triggers=sum(not x["active"] or x["cancel_calls"] != 1 or x["stale_returns"] != 1
                             or x["idle_ms"] is None or x["idle_ms"] < 0 for x in rows),
            changed_recoveries=sum(not x["recovered"] or x["fresh_publications"] != 1 for x in rows),
            max_interrupt_ms=max(idle, default=None), median_interrupt_ms=median(idle) if idle else None,
            median_replacement_ms=median(fresh) if fresh else None,
            **{key: sum(x[key] for x in rows) for key in
               ("stale_samples", "stale_publications", "raw_stale_samples", "queued_stale_starts")},
        )
    return summaries


def interruption_failures(summary):
    failures = []
    for name, modes in summary.items():
        for mode, values in modes.items():
            baseline = summary["accelerate"][mode]["max_interrupt_ms"]
            peak = values["max_interrupt_ms"]
            values["max_interrupt_overhead_ms"] = peak - baseline if None not in (peak, baseline) else None
            for key in (*CANCEL_LIMITS, "bad_triggers", "stale_publications", "raw_stale_samples", "queued_stale_starts"):
                if values[key] is None or values[key] > WAVE_LIMITS.get(key, 0):
                    failures.append(f"{name}.{mode}.{key}")
    return failures


def returned_snr(reference, actual):
    import numpy as np

    if reference.shape != actual.shape:
        raise ValueError("Returned sample clocks differ")
    original = reference.astype("d")
    noise = float(np.sum((original - actual) ** 2))
    return 10 * math.log10(float(np.sum(original ** 2)) / noise) if noise else None


class WaveComparison:
    def __init__(self):
        self.raw = []
        self.gaps = []
        self.returned = []
        self.changed_sizes = 0
        self.changed_raw = 0

    def add(self, before, after):
        expected, reference, base = before
        actual, trial, audit = after
        self.gaps.append(max(0, metrics.quiet_ms(actual) - metrics.quiet_ms(expected)))
        if base["sizes"] != audit["sizes"] or expected.shape != actual.shape:
            self.changed_sizes += 1
        else:
            self.returned.append(returned_snr(expected, actual))
        for left, right, event in zip(reference, trial, audit["events"], strict=True):
            if left.shape != right.shape:
                self.changed_raw += 1
                continue
            self.raw.append(metrics.drift(left, right, event))

    def summary(self):
        finite = [x for x in self.returned if x is not None]
        return (metrics.summary(self.raw) if self.raw else dict(cases=0)) | dict(
            p95_added_pause_ms=metrics.p95(self.gaps), changed_returned_sizes=self.changed_sizes,
            changed_raw_sizes=self.changed_raw, changed_trimmed_sizes=sum(x["trimmed_length_change_ms"] > 0 for x in self.raw),
            returned_comparisons=len(self.returned), exact_returned=len(self.returned) - len(finite),
            minimum_returned_snr_db=min(finite, default=None),
        )


def compare_audio(directory, observed):
    voices = {}
    scores = {pair: WaveComparison() for pair in PAIRS}
    for group, trio in enumerate(HELD):
        for position in range(len(trio)):
            records = {}
            for arm in ARMS:
                key = arm, group, position
                audit = observed[key]
                joined, raw, path = parent.unique_pcm(directory, key, audit)
                if len(joined) != sum(audit["sizes"]):
                    raise ValueError("Missing returned speech samples")
                voices.setdefault(audit["returned_sha256"], path)
                records[arm] = (joined, raw, audit)
            for name, (before, after) in PAIRS.items():
                scores[name].add(records[before], records[after])
    return {name: values.summary() for name, values in scores.items()}, voices


def compare_words(observed, heard):
    series = {name: [] for name in PAIRS}
    for group, trio in enumerate(HELD):
        for position, turn in enumerate(trio):
            text = {arm: heard[observed[arm, group, position]["returned_sha256"]] for arm in ARMS}
            points = {arm: metrics.word_score(turn, transcript) for arm, transcript in text.items()}
            for name, (before, after) in PAIRS.items():
                series[name].append(dict(group=group, reference=points[before], test=points[after],
                                         changed=metrics.words(text[before]) != metrics.words(text[after])))
    return {key: parent.asr_deltas(rows) for key, rows in series.items()}


def quality_failures(acoustic, transcript, panel):
    errors = [key for key, limit in WAVE_LIMITS.items()
              if key not in CANCEL_LIMITS and (acoustic.get(key) is None or acoustic[key] > limit)]
    errors.extend(key for key, maximum in ASR_LIMITS["reserved"].items() if transcript[key] > maximum)
    errors.extend(key for key in ("changed_returned_sizes", "changed_raw_sizes", "changed_trimmed_sizes") if acoustic[key])
    if acoustic["cases"] != panel["model_calls"] or acoustic["returned_comparisons"] != panel["replies"]:
        errors.append("missing_waveforms")
    if any(transcript[key] != panel[key] for key in ("words", "edge_words")):
        errors.append("missing_words")
    for key in ("minimum_finite_snr_db", "minimum_returned_snr_db"):
        if acoustic.get(key) is not None and acoustic[key] < RULES["quality"]["minimum_snr_db"]:
            errors.append(key)
    return errors


def score(work, job):
    directory = work / "panel"
    if seal(directory, job["identity"]) != job["seal"]:
        raise ValueError("The panel changed between measurement and scoring")
    warm, cold, observed, costs = ledger(directory)
    events = {arm: frozen.read(directory, "cancel-" + arm) for arm in ARMS}
    interruptions = {arm: summarize_interruptions(data["events"]) for arm, data in events.items()}
    failed_interruptions = interruption_failures(interruptions)
    times = timing.report(warm, cold)
    wave, voices = compare_audio(directory, observed)
    print("Sealed comparisons complete, transcribing", len(voices), "unique waveforms", flush=True)
    heard = recognize([(path, key) for key, path in sorted(voices.items())])
    asr = compare_words(observed, heard)
    failures = {name: quality_failures(wave[name], asr[name], job["material"]) for name in PAIRS}
    gates = dict(
        controls=not failures["whole_vs_accelerate"], accuracy=job["accuracy_passed"],
        quality=not any(failures.values()), interruption=not failed_interruptions,
        mean_speed=not times["mean_failures"], tail=not times["tail_failures"],
    )
    return dict(
        held_gates_passed=all(gates.values()), gates=gates, per_arm=costs, timing=times,
        wave=wave, asr=asr, distinct_asr_calls=len(heard), quality_failures=failures,
        interruptions=interruptions, interruption_events=events, interruption_failures=failed_interruptions,
        dispatch=routes(observed), engine_speed=sorted({row["engine_speed"] for row in observed.values()}),
        waveform_audits_sha256={a: checksum([observed[k] for k in sorted(observed) if k[0] == a]) for a in ARMS},
    )
