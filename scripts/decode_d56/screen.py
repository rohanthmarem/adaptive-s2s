from __future__ import annotations

from statistics import median

from scripts.decode_d49_results import ORDER, PAIRS, summary
from scripts.reasoning_audio_repair.common import require


def compare(rows, gates, target):
    reference = [rows[a]["ns"]["end_to_ready"] for a, _ in PAIRS]
    candidate = [rows[b]["ns"][target] for _, b in PAIRS]
    deltas = [b - a for a, b in zip(reference, candidate, strict=True)]
    checks = {key: gates[key] for key in ("stall", "last_release", "request_cpu", "turn_cpu")}
    checks.update(paired=median(deltas) <= -200_000_000, absolute=median(candidate) <= 1_489_400_000,
                  all_earlier=max(deltas) < 0)
    return dict(control_ns=reference, tiles_ns=candidate, tiles_median_ns=median(candidate),
                deltas_ns=deltas, median_ns=median(deltas), worst_ns=max(deltas), gates=checks,
                failed=sorted(k for k, passed in checks.items() if not passed), passed=all(checks.values()))


def assess(rows):
    require(len(rows) == len(ORDER), "incomplete_screen")
    for i, (row, variant) in enumerate(zip(rows, ORDER, strict=True)):
        require(type(row["index"]) is int and row["index"] == i and row["variant"] == variant, "counterbalance")
        counts = row["counts"]
        require(all(type(counts[k]) is int and counts[k] == 0 for k in (
            "dropped_jobs", "discarded_jobs", "discarded_frames", "false_previews"
        )), "lost_work")
        ns = row["ns"]
        require(0 < ns["ideal_end_to_ready"] <= ns["end_to_ready"], "invalid_projection")
    paired = []
    for row in rows:
        if row["variant"] == "control":
            ns = row["ns"]
            row = row | {"ns": ns | {"ideal_end_to_ready": ns["end_to_ready"]}}
        paired.append(row)
    result = summary(paired)
    actual = compare(rows, result["gates"], "end_to_ready")
    optimistic = compare(rows, result["gates"], "ideal_end_to_ready")
    if {"absolute", "paired"}.intersection(optimistic["failed"]):
        decision = "structural_veto"
    elif not optimistic["passed"]:
        decision = "guard_veto"
    else:
        decision = "requires_separate_registration"
    return result | dict(actual=actual, optimistic=optimistic, decision=decision, authorized=False)
