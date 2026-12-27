import json
import subprocess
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
    "adapter",
)

FREEZES = {
    "pilot": ("plan",),
    "develop": ("checks_plan", "features"),
    "secondary": ("development", "secondary_plan"),
    "lock_both": ("secondary_development",),
    "score_both": ("predictions", "secondary_predictions"),
    "audit": ("results", "secondary_results"),
}


def history(jobs):
    stamps = {}
    for stage, names in FREEZES.items():
        start = min(j["start_utc"] for j in jobs if j["stage"] == stage)
        for key in names:
            path = EXPERIMENT / f"gap_{key}.json"
            relative = str(path.relative_to(ROOT))
            options = {"cwd": ROOT, "timeout": 3, "stdin": subprocess.DEVNULL}
            commit, clock = subprocess.check_output(
                ["git", "log", "-1", "--format=%H %cI", "--", relative],
                text=True,
                **options,
            ).split()
            stored = subprocess.check_output(
                ["git", "show", commit + ":" + relative], **options
            )
            when = datetime.fromisoformat(clock).astimezone(UTC)
            require(
                when <= datetime.fromisoformat(start) and stored == path.read_bytes(),
                "Invalid freeze history for " + key,
            )
            stamps[key] = {"commit": commit, "utc": when.isoformat(), "precedes": stage}
    return stamps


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
            "adapter",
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
        all(
            json.loads(path.read_bytes())["lock"]
            == digest(EXPERIMENT / "gap_secondary_predictions.json")
            for path in evidence[-2:]
        ),
        "Callback drift",
    )
    report = {
        "issued_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "provenance": manifest(evidence + scripts + tests + [OUTPUT]),
        "committed_freezes": history(jobs),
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
            "adapter": ["gap_predictions.json", "gap_secondary_predictions.json"],
        },
        "cache_and_parameters": "out/reasoning/gap",
        "held_reference_access": ["score_both", "audit"],
        "held_label_free": ["vad", "features", "lock_both", "callback", "adapter"],
        "retry": {
            "stage": "features",
            "reason": "first_full_npz_read_exceeded_combined_memory_limit",
            "resolution": "stream_512_tick_blocks_keep_prior_files_isolated",
        },
        "chart": "nice -n 19 .venv/bin/python -B -S scripts/reasoning_gap_chart.py",
        "aggregate": "nice -n 19 .venv/bin/python -B -S scripts/reasoning_gap_receipt.py",
        "protected_files": "one_shot_freezes_in_new_checkout_keep_existing_receipts_immutable",
        "jobs": jobs,
    }
    write_json(EXPERIMENT / "gap_runs.json", report)


if __name__ == "__main__":
    receipt()
