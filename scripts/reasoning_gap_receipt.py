import json
from datetime import UTC, datetime
from itertools import pairwise

from reasoning_gap_chart import OUTPUT
from reasoning_gap_data import (
    CACHE,
    EXPERIMENT,
    ROOT,
    digest,
    manifest,
    require,
    write_json,
)

ORDER = (
    "pilot",
    "vad",
    "features",
    "develop",
    "test",
    "secondary",
    "lock_both",
    "score_both",
    "audit",
    "callback",
)


def receipt():
    evidence = [
        EXPERIMENT / f"gap_{name}.json"
        for name in (
            "plan",
            "checks_plan",
            "pilot",
            "vad_train_validation_test",
            "features",
            "development",
            "secondary_plan",
            "secondary_development",
            "predictions",
            "secondary_predictions",
            "results",
            "secondary_results",
            "audit",
            "secondary_audit",
            "callback",
        )
    ]
    scripts = sorted((ROOT / "scripts").glob("reasoning_gap_*.py"))
    tests = sorted((ROOT / "tests").glob("test_reasoning_gap*.py"))
    jobs = [
        json.loads(line) for line in (CACHE / "runs.jsonl").read_text().splitlines()
    ]
    done = iter(job["stage"] for job in jobs if job["exit"] == 0)
    require(all(stage in done for stage in ORDER), "Missing or reordered stage")
    for job in jobs:
        if job["exit"] == 0:
            require(
                job["peak_combined_mib"] < job["cap_mib"]
                and job["max_pressure"] <= 2
                and job["swap_growth_mib"] < 8,
                "Guard discrepancy",
            )
    for left, right in pairwise(jobs):
        require(left["end_utc"] <= right["start_utc"], "Overlapping guarded jobs")
    for prefix in ("", "secondary_"):
        audit = json.loads((EXPERIMENT / f"gap_{prefix}audit.json").read_bytes())
        score = EXPERIMENT / f"gap_{prefix}results.json"
        expected = digest(EXPERIMENT / f"gap_{prefix}predictions.json")
        require(
            audit["results"] == digest(score)
            and json.loads(score.read_bytes())["lock"] == expected,
            "Unaudited score",
        )
    require(
        json.loads(evidence[-1].read_bytes())["lock"]
        == digest(EXPERIMENT / "gap_secondary_predictions.json"),
        "Callback drift",
    )
    report = {
        "issued_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "provenance": manifest(evidence + scripts + tests + [OUTPUT]),
        "environment": "local_Mac_only_slots_and_unchanged_caches",
        "invocation": "nice -n 19 .venv/bin/python -B scripts/reasoning_gap_guard.py STAGE --start UTC_START --until UTC_END",
        "time_format": "YYYY-MM-DDTHH:MM:SSZ",
        "stages": list(ORDER),
        "resumable": ["vad", "features"],
        "requires_committed": {
            "secondary": ["gap_development.json", "gap_secondary_plan.json"],
            "lock_both": ["gap_development.json", "gap_secondary_development.json"],
            "score_both": ["gap_predictions.json", "gap_secondary_predictions.json"],
            "audit": ["gap_results.json", "gap_secondary_results.json"],
            "callback": ["gap_results.json", "gap_secondary_results.json"],
        },
        "cache_and_parameters": "out/reasoning/gap",
        "held_join_only": ["score_both", "audit", "callback"],
        "chart": "nice -n 19 .venv/bin/python -B -S scripts/reasoning_gap_chart.py",
        "aggregate": "nice -n 19 .venv/bin/python -B -S scripts/reasoning_gap_receipt.py",
        "protected_files": "one_shot_freezes_in_new_checkout_keep_existing_receipts_immutable",
        "jobs": jobs,
    }
    write_json(EXPERIMENT / "gap_runs.json", report)


if __name__ == "__main__":
    receipt()
