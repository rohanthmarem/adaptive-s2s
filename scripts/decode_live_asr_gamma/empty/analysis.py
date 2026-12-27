from __future__ import annotations

import math
from collections import Counter, defaultdict

from .design import ORDER, SPEC

ARMS = ("stock", "repair")
BAD = {"decoder_error", "backend_failed", "timeout", "cancelled", "discontinuous", "over_window", "mismatch"}
CLOCKS = (
    "ready", "cpu", "wall", "callback", "delivery_lag", "slowest_push", "last_push_lag", "backlog",
    "flush", "align", "stop", "after_decision", "service",
)


def distribution(values):
    data = sorted(values)
    if not data:
        return None

    def q(fraction):
        index = (len(data) - 1) * fraction
        low = int(index)
        return round(data[low] + (index - low) * (data[math.ceil(index)] - data[low]), 6)

    return {"p50": q(0.5), "p95": q(0.95), "max": data[-1], "total": round(sum(data), 6)}


def costs(rows):
    return {
        "n": len(rows), "ms": {key: distribution(r["ms"][key] for r in rows) for key in CLOCKS},
        "threads": distribution(r["threads"] for r in rows),
        "samples": sum(r["samples"] for r in rows),
        "consumed": sum(r["consumed"] for r in rows),
        "frames": sum(r["frames"] for r in rows),
        "accepted": sum(r["accepted"] for r in rows),
        "peak_pending_samples": max(r["peak_pending_samples"] for r in rows),
        "errors": sum(bool(r["error"]) for r in rows),
        "stalls": sum(r["stalls"] for r in rows),
        "callback_overruns": sum(r["ms"]["callback"] > 32 for r in rows),
        "arrival_overruns": sum(r["ms"]["delivery_lag"] > 32 for r in rows),
        "after_one_second": sum(r["ms"]["ready"] > 1000 for r in rows),
        "fallback": sum(r["fallback"] for r in rows), "fallback_repeat": sum(r["fallback_repeat"] for r in rows),
        "status": dict(Counter(r["status"] for r in rows)),
        "native_status": dict(Counter(str(r["native_status"]) for r in rows)),
        "route": dict(Counter(r["decoder"]["route"] for r in rows)),
        **{key: distribution(r["decoder"][key] for r in rows if r["decoder"][key] > 0)
           for key in ("voice_ms", "retry_ms")},
    }


def total(rows, key="score"):
    counts = Counter()
    for row in rows:
        counts.update(row[key])
    return {
        "n": len(rows), **dict(counts), "wer": counts["edits"] / counts["ref"] if counts["ref"] else None,
        "exact": sum(r[key]["edits"] == 0 for r in rows),
        "lexical_output": sum(r[key]["hyp"] > 0 for r in rows),
        "blank": sum(r["decoder"]["blank"] is True for r in rows),
    }


def interval(pairs):
    import numpy as np

    rng = np.random.default_rng(SPEC["bootstrap"]["seed"])
    counts = np.zeros((SPEC["bootstrap"]["draws"], 2), dtype=np.int64)
    for block in (0, 1):
        speakers = defaultdict(lambda: [0, 0])
        for target, base, trial in pairs:
            if target["block"] == block:
                speaker = speakers[target["speaker"]]
                speaker[0] += trial["score"]["edits"] - base["score"]["edits"]
                speaker[1] += base["score"]["ref"]
        if speakers:
            values = np.asarray(list(speakers.values()), dtype=np.int64)
            sampled = rng.integers(0, len(values), size=(len(counts), len(values)))
            counts += values[sampled].sum(axis=1)
    return np.quantile(counts[:, 0] / counts[:, 1], [0.025, 0.975]).tolist()


def check_row(row, target, arm, action):
    from .. import diagnostics

    if (
        row["id"] != target["id"] or row["samples"] != target["samples"]
        or row["threads"] <= 0 or row["frames"] < 0
        or any(not math.isfinite(v) or v < 0 for v in row["ms"].values())
        or row["fallback"] != int(action == "fallback" and row["status"] != "ok")
        or not 0 <= row["fallback_repeat"] <= row["fallback"]
        or (row["native_digest"] is not None) != (row["status"] == "ok")
        or (not row["fallback"] and row["output_digest"] != row["native_digest"])
        or (row["status"] == "ok" and row["text_digest"] != row["raw_text_digest"])
    ):
        raise ValueError("Unpaired output or missing clocks")
    for key in ("score", "raw_score"):
        score = row[key]
        if score["ref"] != len(target["ref"].split()):
            raise ValueError("Reference count changed")
        diagnostics.verify_edits(score, {k: v for k, v in score.items() if k not in ("ref", "hyp", "edits")})
    info = row["decoder"]
    if info["route"] in ("original", "pending"):
        if (
            info["crop"] is not None or info["retry_ms"] or info["voice_ms"]
            or (arm == "repair" and info["blank"])
            or (info["route"] == "original" and info["original"] != row["raw_text_digest"])
        ):
            raise ValueError("Unexpected repair cost")
    elif arm != "repair" or info["blank"] is not True:
        raise ValueError("Nonempty intervention")


def pair(rows, batches, action):
    grouped = defaultdict(list)
    for (block, arm), batch in zip(ORDER, batches, strict=True):
        targets = [r for r in rows if r["block"] == block]
        if Counter([batch["warmup"], *(r["status"] for r in batch["rows"])]) != batch["adapter_counts"]:
            raise ValueError("Missing adapter decision")
        for target, row in zip(targets, batch["rows"], strict=True):
            check_row(row, target, arm, action)
            grouped[arm].append(row)
    return list(zip(rows, grouped["stock"], grouped["repair"], strict=True))


def sound(row):
    return (
        row["status"] not in BAD and not row["error"]
        and row["accepted"] == row["frames"] == (row["samples"] + 511) // 512
        and row["samples"] == row["consumed"]
        and row["decoder"]["original"] is not None
        and row["decoder"]["final_lines"] is not None
        and row["decoder"]["final_lines"] == row["decoder"]["complete_lines"]
        and row["decoder"]["route"] not in {"pending", "retry"}
    )


def evaluate(pairs, action):
    positives = [(r, a, b) for r, a, b in pairs if r["ref"]]
    blanks = [(r, a, b) for r, a, b in positives if a["decoder"]["blank"]]
    nonempty = [(r, a, b) for r, a, b in pairs if not a["decoder"]["blank"]]
    rescued = [
        r for r, a, b in blanks
        if b["status"] == "ok" and b["decoder"]["route"] == "retry_text" and not b["score"]["edits"]
    ]
    planned = SPEC["gates"]

    def edit_delta(group):
        return sum(b["score"]["edits"] - a["score"]["edits"] for _, a, b in group)

    def p95_delta(group):
        if not group:
            return None
        return (
            distribution(b["ms"]["ready"] for _, _, b in group)["p95"]
            - distribution(a["ms"]["ready"] for _, a, _ in group)["p95"]
        )

    cpu = sum(b["ms"]["cpu"] for _, _, b in pairs) / sum(a["ms"]["cpu"] for _, a, _ in pairs)
    gates = {
        "initial_text": all(a["decoder"]["original"] == b["decoder"]["original"] for _, a, b in pairs),
        "nonempty": all(
            a["decoder"]["original"] == a["raw_text_digest"] == b["raw_text_digest"]
            and a["native_digest"] == b["native_digest"] and a["output_digest"] == b["output_digest"]
            and a["status"] == b["status"] and b["decoder"]["route"] == "original"
            for _, a, b in nonempty
        ),
        "full_audio_and_finalization": all(sound(row) for _, a, b in pairs for row in (a, b)),
        "no_callback_overruns": all(row["ms"]["callback"] <= 32 for _, a, b in pairs for row in (a, b)),
        "no_added_negative_words": all(
            b[key]["hyp"] <= a[key]["hyp"] for r, a, b in pairs if not r["ref"] for key in ("score", "raw_score")
        ),
        "no_lost_success": all(
            b["score"]["edits"] == 0 for _, a, b in positives if a["score"]["edits"] == 0
        ),
        "brief_no_worse": edit_delta([p for p in positives if p[0]["kind"] == "brief"]) <= 0,
        "cpu": cpu <= planned["max_cpu_ratio"],
        "tail": p95_delta(pairs) <= planned["max_p95_delta_ms"],
        "nonempty_tail": bool(nonempty) and p95_delta(nonempty) <= planned["max_nonempty_p95_delta_ms"],
    }
    enough = (
        len(blanks) >= planned["minimum_blanks"]
        and len({r["speaker"] for r, _, _ in blanks}) >= planned["minimum_blank_speakers"]
    )
    if action == "native":
        progress = {
            "rescues": len({r["speaker"] for r in rescued}) >= planned["minimum_exact_rescue_speakers"],
            "fewer_errors": edit_delta(positives) < 0,
        }
    else:
        progress = {
            "no_more_errors": edit_delta(positives) <= 0,
            "saves_fallback": sum(a["fallback"] - b["fallback"] for _, a, b in positives) >= 2,
            "cost_or_quality": cpu < 1 or edit_delta(positives) < 0,
        }
    outcome = "no_go"
    if all(gates.values()):
        if not enough:
            outcome = "inconclusive_opportunity"
        elif all(progress.values()):
            outcome = "qualifies"
    return {
        "qualifies": outcome == "qualifies", "state": outcome, "safety": gates, "sufficient_opportunity": enough,
        "benefit": progress, "positive_blanks": len(blanks), "blank_speakers": len({r["speaker"] for r, _, _ in blanks}),
        "accepted_exact_rescues": len(rescued), "rescue_speakers": len({r["speaker"] for r in rescued}),
        "edits_delta": edit_delta(positives), "p95_delta_ms": p95_delta(pairs),
        "nonempty_p95_delta_ms": p95_delta(nonempty), "cpu_ratio": cpu, "change_default": False,
    }


def transitions(pairs):
    return {
        "initial_mismatch": sum(a["decoder"]["original"] != b["decoder"]["original"] for _, a, b in pairs),
        "nonempty_output_mismatch": sum(
            not a["decoder"]["blank"] and a["output_digest"] != b["output_digest"] for _, a, b in pairs
        ),
        "fewer_edits": sum(b["score"]["edits"] < a["score"]["edits"] for _, a, b in pairs),
        "more_edits": sum(b["score"]["edits"] > a["score"]["edits"] for _, a, b in pairs),
        "new_negative_output": sum(
            not r["ref"] and not a["score"]["hyp"] and bool(b["score"]["hyp"]) for r, a, b in pairs
        ),
        "native_status": dict(Counter(f'{a["status"]}->{b["status"]}' for _, a, b in pairs)),
    }


def collect(rows, batches, action, cohort):
    pairs = pair(rows, batches, action)
    spoken = [p for p in pairs if p[0]["ref"]]
    groups = {
        "speech": spoken,
        **{k: [p for p in pairs if p[0]["kind"] == k] for k in ("brief", "regular", "silence", "noise", "environment")},
        "initial_blank_speech": [p for p in spoken if p[1]["decoder"]["blank"]],
        "initial_nonempty": [p for p in pairs if not p[1]["decoder"]["blank"]],
        "all": pairs,
    }
    result = {
        "decision": evaluate(pairs, action), "groups": {},
        "startup": [dict(block=i, arm=a, **b["startup"], process_cpu_ms=b["process_cpu_ms"])
                    for (i, a), b in zip(ORDER, batches, strict=True)],
    }
    for key, group in groups.items():
        if not group:
            continue
        stats = {"transitions": transitions(group)}
        for i, arm in enumerate(ARMS, 1):
            records = [p[i] for p in group]
            empty = [r["decoder"] for r in records if r["decoder"]["blank"]]
            stats[arm] = {
                "delivered": total(records), "unaligned": total(records, "raw_score"), "cost": costs(records),
                "blank_partial_text": sum(r["partial_text"] for r in empty),
                "blank_no_final_line": sum(r["final_lines"] == 0 for r in empty),
                "blank_no_interim_pass": sum(not r["passes"] for r in empty),
            }
        stats["paired_ready_delta_ms"] = distribution(b["ms"]["ready"] - a["ms"]["ready"] for _, a, b in group)
        if key in ("speech", "brief", "regular"):
            stats["paired_wer_delta_95"] = interval(group)
        result["groups"][key] = stats
    if cohort == "commands":
        result["words"] = {
            word: {arm: total([p[i] for p in spoken if p[0]["ref"] == word]) for i, arm in enumerate(ARMS, 1)}
            for word in sorted({r["ref"] for r, _, _ in spoken})
        }
    return result
