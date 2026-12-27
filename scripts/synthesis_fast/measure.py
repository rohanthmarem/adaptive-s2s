from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from statistics import median

from .bundle import MODES
from .study import BOOTSTRAPS, INTERRUPT_MS, LIMITS, ROUNDS, SEED, SPLITS, STRATA, checksum

CLOCKS = ("first_wall_ms", "first_cpu_ms", "full_wall_ms", "full_cpu_ms", "first_audible_ms")
WALL = ("first_wall_ms", "full_wall_ms")
RANK = (*WALL, "full_cpu_ms")


def edges(audio):
    import numpy as np

    active = np.flatnonzero(np.abs(audio) > 0.001)
    if not active.size:
        raise ValueError("Missing speech in returned waveform")
    return int(active[0]), len(audio) - 1 - int(active[-1])


def pauses(audio):
    import numpy as np

    indices = np.flatnonzero(np.diff(np.r_[False, audio == 0, False])).reshape(-1, 2)
    return [(int(a), int(b)) for a, b in indices if b - a >= 1200]


def pcm16(audio):
    import numpy as np

    return np.rint(np.clip(audio * 32768, -32768, 32767)).astype("<i2")


def waveform(reference, candidate):
    import numpy as np

    for audio in (reference, candidate):
        if audio.dtype != np.float32 or audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
            raise ValueError("Invalid audio for comparison")
    quiet = pauses(reference)
    result = dict(
        length_delta=len(candidate) - len(reference), reference_pauses=len(quiet),
        pauses_equal=quiet == pauses(candidate), reference_max=float(np.abs(reference).max()),
        candidate_max=float(np.abs(candidate).max()),
        edge_shift=max(abs(a - b) for a, b in zip(edges(reference), edges(candidate), strict=True)),
        exact=bool(np.array_equal(reference.view("u4"), candidate.view("u4"))),
        pcm16_exact=bool(np.array_equal(pcm16(reference), pcm16(candidate))),
    )
    if result["length_delta"]:
        return result
    difference = reference.astype("d") - candidate
    err = float(np.sum(difference**2))
    ref = float(np.sum(reference.astype("d")**2))
    result.update(
        snr_db=10 * math.log10(ref / err) if err else None,
        max_error=float(np.max(np.abs(difference))),
        added_clipped=int(np.sum((np.abs(candidate) > 1) & (np.abs(reference) <= 1))),
    )
    return result


def wave_summary(values):
    finite_snr = [x["snr_db"] for x in values if x.get("snr_db") is not None]
    return dict(
        comparisons=len(values), float32_identical=sum(x["exact"] for x in values),
        pcm16_identical=sum(x["pcm16_exact"] for x in values),
        length_mismatches=sum(x["length_delta"] != 0 for x in values),
        max_length_difference=max(abs(x["length_delta"]) for x in values),
        reference_pauses=sum(x["reference_pauses"] for x in values),
        pause_mismatches=sum(not x["pauses_equal"] for x in values),
        max_edge_shift_samples=max(x["edge_shift"] for x in values),
        min_finite_snr_db=round(min(finite_snr), 4) if finite_snr else None,
        max_abs_error=max(x.get("max_error", 0) for x in values),
        max_reference_peak=max(x["reference_max"] for x in values),
        max_candidate_peak=max(x["candidate_max"] for x in values),
        added_clipped_samples=sum(x.get("added_clipped", 0) for x in values),
    )


def valid_quality(waves, cancellation):
    return (
        waves["comparisons"] > 0 and not waves["length_mismatches"] and not waves["pause_mismatches"]
        and waves["max_edge_shift_samples"] <= LIMITS["max_edge_shift_samples"]
        and (waves["min_finite_snr_db"] is None or waves["min_finite_snr_db"] >= LIMITS["snr_db"])
        and waves["max_abs_error"] <= LIMITS["max_abs_error"]
        and waves["added_clipped_samples"] <= LIMITS["max_added_clipped_samples"]
        and not cancellation["stale_samples"] and not cancellation["changed_recoveries"]
        and cancellation["peak_idle_penalty_ms"] <= LIMITS["max_cancellation_penalty_ms"]
    )


def timing(values):
    ordered = sorted(values)
    return dict(median=round(median(ordered), 4), p90=round(ordered[math.ceil(0.9 * len(ordered)) - 1], 4),
                mean=round(sum(ordered) / len(ordered), 4), maximum=round(ordered[-1], 4))


def compare_interrupts(control, candidate):
    if any(tuple(x["delay_ms"] for x in rows) != INTERRUPT_MS for rows in (control, candidate)):
        raise ValueError("Missing cancellation")
    return dict(
        per_arm=len(control), stale_samples=sum(x["stale_samples"] for x in control + candidate),
        changed_recoveries=sum(not x["own_recovery_exact"] for x in control + candidate),
        control_idle_ms=timing(x["idle_ms"] for x in control), candidate_idle_ms=timing(x["idle_ms"] for x in candidate),
        peak_idle_penalty_ms=max(x["idle_ms"] for x in candidate) - max(x["idle_ms"] for x in control),
        candidate_call_ms=timing(x["call_ms"] for x in candidate),
    )


def ratio(rows, key):
    return sum(row["trial"][key] for row in rows) / sum(row["control"][key] for row in rows)


def intervals(rows):
    import numpy as np

    groups = sorted({x["group"] for x in rows})
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(groups), size=(BOOTSTRAPS, len(groups)))
    result = {}
    for key in CLOCKS:
        sums = np.array([[sum(x[arm][key] for x in rows if x["group"] == group)
                          for arm in ("control", "trial")] for group in groups])
        totals = sums[draws].sum(axis=1)
        interval = np.quantile(totals[:, 1] / totals[:, 0], [0.025, 0.975])
        result[key] = interval.round(6).tolist()
    return result


def paired_times(rows):
    bounds = intervals(rows)
    result = {}
    for key in CLOCKS:
        deltas = [row["trial"][key] - row["control"][key] for row in rows]
        result[key] = dict(
            control=timing(row["control"][key] for row in rows), candidate=timing(row["trial"][key] for row in rows),
            ratio=round(ratio(rows, key), 6), ratio_95=bounds[key], faster=sum(d < 0 for d in deltas),
            median_paired_ms=round(median(deltas), 4),
        )
    return result


def stratify(rows, attribute):
    output = {}
    for name in sorted({row[attribute] for row in rows}):
        subset = [x for x in rows if x[attribute] == name]
        output[str(name)] = dict(
            pairs=len(subset), ratios={k: round(ratio(subset, k), 6) for k in RANK},
            mean_delta_ms={k: round(sum(x["trial"][k] - x["control"][k] for x in subset) / len(subset), 3)
                           for k in WALL},
        )
    return output


def verdict(paired, slices, quality):
    decision = dict(
        quality=quality,
        wall=all(paired[k]["ratio"] <= LIMITS[k.removesuffix("_ms") + "_ratio"] for k in WALL),
        cpu=paired["full_cpu_ms"]["ratio"] <= LIMITS["full_cpu_ratio"],
        precision=all(paired[k]["ratio_95"][1] < 1 for k in WALL),
        order=all(row["ratios"][k] < LIMITS["reverse_wall_ratio"]
                  for split in ("repeat", "order") for row in slices[split].values() for k in WALL),
        strata=all(row["ratios"][k] <= LIMITS["stratum_wall_ratio"] for row in slices["stratum"].values() for k in WALL),
    )
    return decision | {"useful": all(decision.values())}


def choose(results):
    eligible = [name for name in MODES if results[name]["decision"]["quality"]]
    if not eligible:
        return None

    def rank(name):
        costs = [results[name]["warm"][k]["ratio"] for k in RANK]
        goals = [LIMITS[k.removesuffix("_ms") + "_ratio"] for k in RANK]
        meets_targets = all(x <= goal for x, goal in zip(costs, goals, strict=True))
        return not meets_targets, math.prod(costs)

    return min(eligible, key=rank)


def audio_digest(audio):
    return hashlib.sha256(memoryview(audio).cast("B")).hexdigest()


class Ledger:
    def __init__(self, split, arms):
        self.split = split
        self.arms = arms
        self.turns = {arm: [] for arm in arms}
        self.cold = {arm: [] for arm in ("control", *arms)}
        self.waves = {arm: [] for arm in arms}
        self.cancellations = {}
        self.audio = {arm: [] for arm in ("control", *arms)}

    def collect(self, directories, block=None):
        import numpy as np

        measurements = {arm: json.loads((directory / "metrics.json").read_text())
                        for arm, directory in directories.items()}
        cold = measurements["control"]
        if block:
            group = SPLITS[self.split][block.group]
            keys = ["cold", *(f"{i}_{j}" for i in block.positions for j in range(len(group[i].phrases)))]
            for arm, data in measurements.items():
                self.cold[arm].append(data["setup"])
        else:
            keys = ["cold", *(f"recovery_{n}" for n in INTERRUPT_MS)]
        with np.load(directories["control"] / "audio.npz") as reference:
            if sorted(reference.files) != sorted(keys):
                raise ValueError("Incomplete control audio")
            source = {key: reference[key] for key in keys}
        self.audio["control"].extend(audio_digest(source[key]) for key in keys)
        for arm in self.arms:
            with np.load(directories[arm] / "audio.npz") as candidate:
                if sorted(candidate.files) != sorted(keys):
                    raise ValueError("Incomplete trial audio")
                for key in keys:
                    signal = candidate[key]
                    self.audio[arm].append(audio_digest(signal))
                    self.waves[arm].append(waveform(source[key], signal))
            trial = measurements[arm]
            if block is None:
                self.cancellations[arm] = compare_interrupts(cold["interrupts"], trial["interrupts"])
                continue
            order = "control_first" if block.arms.index("control") < block.arms.index(arm) else "candidate_first"
            for i in block.positions:
                reference_times, actual = cold["turns"][str(i)], trial["turns"][str(i)]
                if any(actual[key] != reference_times[key] for key in
                       ("engine_speed", "signature", "graph_calls", "graph_reports_duration")):
                    raise ValueError("Mismatched input tokens, voice, calibrated speed or duration")
                self.turns[arm].append(dict(group=block.group, repeat=block.repeat, stratum=STRATA[i], order=order,
                                            control=reference_times, trial=actual))

    def report(self):
        expected = Counter((i, r, s) for i in range(len(SPLITS[self.split]))
                           for r in range(ROUNDS[self.split]) for s in STRATA)
        summaries = {}
        for arm in self.arms:
            rows = self.turns[arm]
            if Counter((x["group"], x["repeat"], x["stratum"]) for x in rows) != expected:
                raise ValueError("Incomplete paired measurements")
            waves = wave_summary(self.waves[arm])
            cancel = self.cancellations[arm]
            paired = paired_times(rows)
            slices = {k: stratify(rows, k) for k in ("repeat", "order", "stratum")}
            summaries[arm] = dict(
                pairs=len(rows), warm=paired, slices=slices, audio=waves,
                identical_graph_feeds=sum(x["control"]["graph_calls"] for x in rows),
                graph_has_duration_output=all(x["control"]["graph_reports_duration"] for x in rows),
                calibrated_speeds=sorted({x["control"]["engine_speed"] for x in rows}),
                total_control_seconds=round(sum(x["control"]["samples"] for x in rows) / 24000, 4),
                total_candidate_seconds=round(sum(x["trial"]["samples"] for x in rows) / 24000, 4),
                cancellation=cancel, decision=verdict(paired, slices, valid_quality(waves, cancel)),
                timing_sha256=checksum(rows),
            )
        startup = {name: dict(processes=len(rows), **{k: timing(x[k] for x in rows) for k in rows[0]})
                   for name, rows in self.cold.items()}
        return dict(
            estimates=summaries, cold=startup,
            ordered_float32_sha256={arm: checksum(seen) for arm, seen in self.audio.items()},
            selected=choose(summaries) if self.split == "development" else self.arms[0],
        )
