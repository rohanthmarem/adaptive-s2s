from __future__ import annotations

from statistics import mean

from decode_opening_data import lines, read
from decode_wake_clock import MS, PERIOD
from decode_word_data import DEST as WORD
from decode_word_data import OLD
from decode_word_study import intervals, percentile


def stats(values):
    items = list(values)
    return {
        "n": len(items),
        "mean": round(mean(items), 3),
        "p50": round(percentile(items, 0.5), 3),
        "p95": round(percentile(items, 0.95), 3),
        "min": round(min(items), 3),
        "max": round(max(items), 3),
    }


def paired(a, b, *, tolerance=0):
    gains = [x - y for x, y in zip(a, b, strict=True)]
    return stats(gains) | {
        "p95_shift": round(percentile(a, 0.95) - percentile(b, 0.95), 3),
        "earlier": sum(d > tolerance for d in gains),
        "later": sum(d < -tolerance for d in gains),
        "tie_ms": tolerance,
    }


def arm(rows, name):
    items = [r["observed"][name] for r in rows]
    words = [v for v in items if "sample" in v]
    return {
        "handoff_ms": stats(v["handoff_us"] / 1000 for v in items),
        "onset_grid_ms": stats(v["onset_sample"] / MS for v in items),
        "word_grid_ms": stats(v["sample"] / MS for v in words),
        "word_wall_ms": stats(v["word_us"] / 1000 for v in words),
        "callback_count": sum(v["calls"] for v in items),
        "late_by_full_period": sum(v["late"] for v in items),
        "peak_callback_lag_ms": max(v["max_lag_us"] for v in items) / 1000,
        "peak_mic_lag_ms": max(v["max_input_lag_us"] for v in items) / 1000,
        "peak_inserted_gap_ms": round(max(max(v["gaps"], default=0) for v in items) / MS, 3),
    }


def changes(rows, reference, candidate, *, bootstrap=False):
    pairs = [(r["observed"][reference], r["observed"][candidate]) for r in rows]
    if not pairs:
        raise ValueError("Empty comparison")

    def metrics(field, scale, tolerance=0):
        sample = [(a[field] / scale, b[field] / scale) for a, b in pairs if field in a and field in b]
        if not sample:
            return None
        return paired(*zip(*sample, strict=True), tolerance=tolerance)

    same = 0
    increases = []
    for a, b in pairs:
        if (a["playback"] == b["playback"]) != (a["gaps"] == b["gaps"]):
            raise ValueError("A gap-free translation must reproduce the whole stream")
        same += a["playback"] == b["playback"]
        increases.extend(y - x for x, y in zip(a["gaps"], b["gaps"], strict=True))
    result = {
        "n": len(pairs),
        "same_stream_after_start": same,
        "max_gap_increase_ms": round(max([0, *increases]) / MS, 3),
        "handoff_saved_ms": metrics("handoff_us", 1000, 1),
        "onset_grid_saved_ms": metrics("onset_sample", MS),
        "word_grid_saved_ms": metrics("sample", MS),
        "word_wall_saved_ms": metrics("word_us", 1000, 1),
    }
    if bootstrap:
        grouped = [
            (row["group"], a["word_us"] / 1000, (a["word_us"] - b["word_us"]) / 1000)
            for row, (a, b) in zip(rows, pairs, strict=True)
            if "word_us" in a and "word_us" in b
        ]
        result["cluster"] = intervals(grouped)
    return result


def guards(change):
    wall = change["word_wall_saved_ms"]
    return {
        "playback_identical_including_gaps": change["same_stream_after_start"] == change["n"],
        "word_mean_lower_positive": change["cluster"]["mean_ci95"][0] > 0,
        "p95_did_not_worsen_over_8_ms": wall["p95_shift"] >= -8,
        "worst_word_did_not_worsen_over_8_ms": wall["min"] >= -8,
    }


def report(rows, panel):
    tests = [
        ("poll32", "wake32"),
        ("poll32", "poll8"),
        ("poll32", "wake8"),
        ("poll8", "wake8"),
    ]
    scores = {f"{a}_to_{b}": changes(rows, a, b, bootstrap=True) for a, b in tests}
    result = {
        "n": len(rows),
        "groups": len({r["group"] for r in rows}),
        "arms": {k: arm(rows, k) for k in PERIOD},
        "contrasts": scores,
        "gates": {k: guards(value) for k, value in scores.items()},
        "aligned": sum("sample" in r["observed"]["poll32"] for r in rows),
        "long": changes([r for r in rows if r["long"]], "poll32", "wake32"),
        "short_control": changes([r for r in rows if not r["long"]], "poll32", "wake32"),
    }
    if panel == "development":
        return result
    previous = {entry["case"]: entry for entry in lines(OLD / "held.jsonl")}
    if set(previous) != {r["id"] for r in rows}:
        raise ValueError("Incomplete overlap with archived early speech controls")
    bounded = [r for r in rows if "body_bound_ms" in previous[r["id"]]["lead"]]
    delayed = [r for r in bounded if previous[r["id"]]["lead"]["body_bound_ms"] > 0]
    if (len(bounded), len(delayed)) != (30, 7):
        raise ValueError("The prespecified diagnostic subsets changed")
    for subset, label in [(bounded, "all_30"), (delayed, "previously_later_7")]:
        result[label] = {k: changes(subset, "poll32", k) for k in ("wake32", "wake8")}
    identity = read(WORD / "identity.json")["panels"][panel]["variants"]["known_long"]
    forecast = read(WORD / "cost.json")["panels"][panel]
    result["previous_simulation_without_mic_gate"] = {
        "forecast_with_faster_tick": identity["word_saved_ms"],
        "forecast_alone": forecast["difference_ms"],
    }
    return result
