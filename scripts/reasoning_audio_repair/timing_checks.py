from __future__ import annotations

from math import ceil, fsum, isclose, isfinite

from .common import PLAN, check_id, require
from .pcm import RATES


def number(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def check_work(work):
    require(set(work) == {"unique", "frames", "seconds", "nominal_30s_windows", "rates"}
            and work["rates"] and set(work["rates"]) <= {str(rate) for rate in RATES}, "work_keys")
    for rate, row in work["rates"].items():
        require(set(row) == {"turns", "frames", "seconds", "windows"}
                and all(type(row[k]) is int and row[k] > 0 for k in ("turns", "frames", "windows"))
                and row["windows"] >= row["turns"] and row["seconds"] == row["frames"] / int(rate),
                "rate_fields")
    for total, item in (("unique", "turns"), ("frames", "frames"), ("nominal_30s_windows", "windows")):
        require(work[total] == sum(row[item] for row in work["rates"].values()), "work_totals")
    require(work["seconds"] == fsum(row["seconds"] for row in work["rates"].values()), "work_duration")


def check_pilot(result, prepared):
    clocks = {"unique_clips", "frames", "cached_clips", "model_load_ns", "computed_ns", "asr_ns",
              "stage_ns", "total_ns"}
    require(set(result) == {"pin", "cost", "forecast", *clocks}, "pilot_fields")
    check_id(result["pin"])
    require(all(type(result[k]) is int and result[k] >= 0 for k in clocks)
            and result["total_ns"] >= result["stage_ns"] >= result["model_load_ns"] + result["computed_ns"]
            and result["model_load_ns"] > 0 and result["asr_ns"] == result["computed_ns"] > 0
            and result["cached_clips"] == 0, "invalid_clocks")
    costs, forecast = result["cost"], result["forecast"]
    samples = {"duration_s", "input_ms", "recognition_ms", "per_clip_ms", "final_clip_ms"}
    fields = {"dialogues", "turns", "unique_pcm_with_rate", "read_check_resample_seconds",
              "recognition_seconds", "total_clip_seconds", "real_time_factor", "recognition_real_time_factor"}
    require(set(costs) == {"work", "phase_by_rate", *samples, *fields} and all(number(costs[k]) for k in fields),
            "cost_fields")
    pilot = costs["work"]
    check_work(pilot)
    require(costs["dialogues"] == PLAN["selection"]["pilot"]["first"]
            and pilot["unique"] == costs["turns"] == result["unique_clips"]
            and pilot["frames"] == result["frames"] and 0 < costs["unique_pcm_with_rate"] <= pilot["unique"]
            and costs["total_clip_seconds"] == result["asr_ns"] / 1e9
            and isclose(costs["recognition_seconds"] + costs["read_check_resample_seconds"],
                        costs["total_clip_seconds"])
            and costs["real_time_factor"] == costs["total_clip_seconds"] / pilot["seconds"]
            and costs["recognition_real_time_factor"] == costs["recognition_seconds"] / pilot["seconds"],
            "pilot_time_totals")
    rates = costs["phase_by_rate"]
    require(set(rates) == set(pilot["rates"])
            and all(set(value) == {"input_ns", "recognition_ns"}
                    and all(type(t) is int and t >= 0 for t in value.values()) for value in rates.values())
            and sum(r["input_ns"] for r in rates.values()) / 1e9 == costs["read_check_resample_seconds"]
            and sum(r["recognition_ns"] for r in rates.values()) / 1e9 == costs["recognition_seconds"],
            "phase_coverage")
    for name in samples:
        stats = costs[name]
        count = costs["dialogues"] if name == "final_clip_ms" else pilot["unique"]
        require(set(stats) == {"count", "mean", "p50", "p95", "max"} and stats["count"] == count
                and all(number(x) for x in stats.values()) and stats["p50"] <= stats["p95"] <= stats["max"],
                "pilot_quantiles")
    scalar = {"remaining_dialogues", "unseen_rate_clips", "estimated_input_s", "estimated_overhead_s", "reserved_s"}
    require(set(forecast) == {"work", "estimated_work_s", *scalar} and all(number(forecast[k]) for k in scalar),
            "forecast_fields")
    todo = forecast["work"]
    check_work(todo)
    require(forecast["remaining_dialogues"] + costs["dialogues"] == prepared["tasks"]
            and todo["unique"] + pilot["unique"] == prepared["unique"] == prepared["turns"]
            and todo["frames"] + pilot["frames"] == prepared["frames"]
            and abs((todo["seconds"] + pilot["seconds"]) * 1000 - prepared["duration_ms"]) <= 0.500001,
            "work_coverage")
    require(set(prepared["rates"]) == set(todo["rates"]) | set(pilot["rates"]), "changed_rates")
    for rate, expected in prepared["rates"].items():
        for key, field in (("turns", "clips"), ("frames", "frames")):
            require(sum(group["rates"].get(rate, {}).get(key, 0) for group in (pilot, todo)) == expected[field],
                    "rate_coverage")
    estimates = forecast["estimated_work_s"]
    require(set(estimates) == {"seconds", "unique", "nominal_30s_windows", "dialogues", "rate_and_seconds",
                               "rate_and_nominal_30s_windows"} and all(number(x) for x in estimates.values())
            and forecast["reserved_s"] == ceil(1.5 * (max(estimates.values()) + forecast["estimated_overhead_s"])) + 10,
            "forecast_budget")
