from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from dataclasses import replace
from statistics import mean

from decode_opening_clock import (
    RATE,
    exact_preview_oracle,
    omit_oracle,
    prefill_oracle,
    readback,
    shift,
    speculate,
    time_blocks,
)
from decode_opening_data import DEST, LOCK, UPSTREAM, group_overlaps, load, read
from decode_opening_draft import verify_clock, verify_trace
from decode_opening_freeze import protocol
from spoken_reasoning import digest, encode, write_json
from synthesis_schedule import key, percentiles

REGISTRATION_SHA = "abafc841998c8a19df4f82f12a3f2bb6873bdebcc62640da518050ef09d49486"


def average(values):
    return round(mean(values), 3) if values else None


def interval(items, plan):
    groups = defaultdict(list)
    for group, value in items:
        if value is not None:
            groups[group].append(value)
    if not groups:
        return None
    data = [(sum(v), len(v)) for v in groups.values()]
    rng = random.Random(plan["seed"])
    samples = []
    for _ in range(plan["replicates"]):
        drawn = rng.choices(data, k=len(data))
        sums, counts = zip(*drawn, strict=True)
        samples.append(sum(sums) / sum(counts))
    samples.sort()
    return {"groups": len(data), "mean_ci95_ms": [round(samples[int(p * (len(samples) - 1))], 3) for p in plan["ci"]]}


def summary(series):
    present = [item for item in series if item is not None]
    if not present:
        return None
    return {
        **percentiles(present),
        "mean": average(present),
        "earlier": sum(x > 0.01 for x in present),
        "later": sum(x < -0.01 for x in present),
        "worst": round(min(present), 3),
        "best": round(max(present), 3),
    }


def callback(rows, changes):
    means, more, excess, maxima = [], [], [], []
    for phase in range(32):
        projected = [shift(t, c, phase) for t, c in zip(rows, changes, strict=True)]
        means.append(average([z["content"] for z in projected if z["content"] is not None]))
        more.append(sum(z["before_gap"] <= 80 < z["after_gap"] for z in projected))
        excess.append(sum(z["after_gap"] > 80 for z in projected))
        maxima.append(max(z["after_gap"] for z in projected))
    return {
        "mean_content_saved_ms_range": [min(means), max(means)],
        "worst_new_gaps_over_80ms": max(more),
        "worst_total_gaps_over_80ms": max(excess),
        "maximum_gap_ms": round(max(maxima), 3),
    }


def compare(rows, changes, plan):
    pairs = list(zip(rows, changes, strict=True))
    results = [shift(t, c) for t, c in pairs]
    grouped = [(t.group, v["content"]) for t, v in zip(rows, results, strict=True)]
    active = [s for c, s in zip(changes, results, strict=True) if c.proposal]
    aligned = [s for s in results if s["content"] is not None]
    content = [
        r.metrics["content_word_ms"] - s["content"]
        for r, s in zip(rows, results, strict=True)
        if s["content"] is not None
    ]
    return {
        "n": len(pairs),
        "triggered": len(active),
        "triggered_groups": len({t.group for t, c in pairs if c.proposal}),
        "by_status": Counter(c.reason for c in changes),
        "omitted": sum(c.omitted for c in changes),
        "same_ordered_audio_blocks_assumed": sum(c.omitted == 0 for c in changes),
        "content_request_ms": {**percentiles(content), "mean": average(content)},
        "all_content_saved_ms": {**summary([s["content"] for s in results]), **interval(grouped, plan["bootstrap"])},
        "triggered_content_saved_ms": summary([s["content"] for s in active]),
        "aligned_onset_saved_ms": summary([s["onset"] for s in aligned]),
        "audible_to_aligned_interval_saved_ms": summary([s["content"] - s["onset"] for s in aligned]),
        "other_saved_ms": {k: summary([s[k] for s in results]) for k in ("onset", "phrase", "last")},
        "callback_sweep": callback(rows, changes),
    }


def draft(rows, spec, force_miss=False, perfect=False):
    trigger = tuple(spec["after"])
    table = {trigger: tuple(spec["draft"])}
    return [verify_trace(r, table, len(trigger), force_miss, perfect) for r in rows]


def clocks(rows, decisions, extra, rollback, fixed=0):
    changed = []
    for row, v in zip(rows, decisions, strict=True):
        c = verify_clock(row, v, extra, rollback)
        if fixed:
            c = replace(c, blocks=tuple(replace(b, time=b.time + fixed / 1000) for b in c.blocks))
        changed.append(c)
    return changed


def gain(rows, decisions, extra, rollback, fixed=0):
    scenarios = clocks(rows, decisions, extra, rollback, fixed)
    outcomes = [shift(t, c) for t, c in zip(rows, scenarios, strict=True)]
    return average([s["content"] for s in outcomes if s["content"] is not None])


def break_even(rows, decisions, extra, rollback, fixed):
    def positive(cost):
        return gain(rows, decisions, extra if fixed else cost, rollback, cost if fixed else 0) > 0

    if not positive(0):
        return None
    low, high = 0, 400
    if positive(high):
        raise ValueError("Break-even cost out of bounds")
    while high > low + 1:
        mid = (low + high) // 2
        if positive(mid):
            low = mid
        else:
            high = mid
    return low


def costs(rows, decisions, plan):
    budget = plan["budget_sensitivity"]
    cost = plan["primary"]["extra_verification_ms_over_one_serial_step"]
    undo = plan["primary"]["additional_rollback_ms_if_any_rejected"]
    return {
        "extra_ms": budget["extra_ms"],
        "mean_content_saved_ms_by_rollback_ms": {
            str(r): [gain(rows, decisions, e, r) for e in budget["extra_ms"]] for r in budget["rollback_ms"]
        },
        "fixed_ms_every_request": [0, 5, 10, 20, 30, 40, 50, 60],
        "mean_content_saved_ms_by_fixed_ms": [
            gain(rows, decisions, cost, undo, d) for d in (0, 5, 10, 20, 30, 40, 50, 60)
        ],
        "largest_extra_batch_ms_for_positive_mean": break_even(rows, decisions, cost, undo, False),
        "largest_fixed_ms_for_positive_mean": break_even(rows, decisions, cost, undo, True),
    }


def rollout(rows, plan, spec, reused):
    extra = plan["primary"]["extra_verification_ms_over_one_serial_step"]
    undo = plan["primary"]["additional_rollback_ms_if_any_rejected"]
    arms = {
        "observed_matches": (draft(rows, spec), extra, undo),
        "observed_free_verification": (draft(rows, spec), 0, 0),
        "all_match_oracle": (draft(rows, spec, perfect=True), extra, undo),
        "all_miss": (draft(rows, spec, force_miss=True), extra, undo),
        "all_miss_stress": (draft(rows, spec, force_miss=True), *plan["budget_sensitivity"]["stress_all_misses_ms"]),
    }
    observed = arms["observed_matches"][0]
    checks = [v for v in observed if v]
    out = {
        "accepted": Counter(v.accepted for v in checks),
        "rollback_depth": Counter(v.rollback for v in checks),
        "drafted_pieces": sum(v.suggested for v in checks),
        "accepted_pieces": sum(v.accepted for v in checks),
        "gross_decoder_ms": summary([(v.bonus - v.step) * 1000 for v in checks]),
        "costs": costs(rows, observed, plan),
        "measured_reuse_clock_incremental": compare(reused, clocks(reused, draft(reused, spec), extra, undo), plan),
    }
    for name, values in arms.items():
        out[name] = compare(rows, clocks(rows, *values), plan)
    return out


def alternative_arms(rows, plan):
    vocabulary = plan["alternatives"]["verified_phrase"]
    guesses = [r.dispatch(vocabulary["table"]) for r in rows]
    match = {}
    for cost in [vocabulary["miss_cost_ms"], *vocabulary["miss_sensitivity_ms"]]:
        outcomes = [speculate(r, g, cost / 1000) for r, g in zip(rows, guesses, strict=True)]
        match[f"phrase_prediction_miss_{cost}ms"] = outcomes
    return {
        **match,
        "guarded_readback": [readback(r) for r in rows],
        "oracle_elide_all_separate": [omit_oracle(r) for r in rows],
        "oracle_elide_got_it": [omit_oracle(r, ack_only=True) for r in rows],
        "oracle_four_piece_prefill": [prefill_oracle(r, 4) for r in rows],
        "oracle_first_phrase": [
            r.preserved
            if r.observed["renders"][0]["text"] != r.head["text"]
            else speculate(r, exact_preview_oracle(r), 0, False)
            for r in rows
        ],
    }


def original(rows):
    result = {}
    for metric in ("onset_ms", "content_phrase_ms", "content_word_ms"):
        values = [r.metrics[metric] for r in rows if r.metrics[metric] is not None]
        result[metric] = {**percentiles(values), "mean": average(values)}
    for name, subset in {
        "all": rows,
        "within_initial_phrase": [r for r in rows if not r.index],
        "after_standalone_lead": [r for r in rows if r.index],
    }.items():
        values = [
            r.metrics["content_word_ms"] - r.metrics["onset_ms"]
            for r in subset
            if r.metrics["content_word_ms"] is not None
        ]
        result[name] = {
            "n": len(subset),
            "aligned": len(values),
            "audible_to_content_ms": {**percentiles(values), "mean": average(values)},
        }
    target = read(UPSTREAM)["runs"]["pacedheld4"]["post_hoc_opening_only_estimate"]["baseline_critical_path_ms"]
    if result["all"]["audible_to_content_ms"] != target["first_audible_to_aligned_content"]:
        raise ValueError("Prior opening interval changed")
    if result["content_word_ms"] != target["request_to_aligned_content"]:
        raise ValueError("Prior aligned words changed")
    return result


def event_rows(rows, plan):
    tables = {name: draft(rows, spec) for name, spec in plan["drafts"].items()}
    extra = plan["primary"]["extra_verification_ms_over_one_serial_step"]
    undo = plan["primary"]["additional_rollback_ms_if_any_rejected"]
    for i, t in enumerate(rows):
        out = {
            "id": t.key,
            "group": t.group,
            "suite": t.suite,
            "speech_sha256": key(t.tokens["text"]),
            "voice_speed": t.observed["speed"],
            "anchor_block": t.index,
            "block_samples": [block.samples for block in t.blocks],
            "original_ms": {
                k: t.metrics[k] for k in ("onset_ms", "content_word_ms", "content_phrase_ms", "final_ms", "max_gap_ms")
            },
            "draft": {},
        }
        for name, table in tables.items():
            v = table[i]
            if not v:
                continue
            diff = shift(t, verify_clock(t, v, extra, undo))
            out["draft"][name] = {
                "accepted": v.accepted,
                "rollback": v.rollback,
                "step_s": v.step,
                "bonus_s": v.bonus,
                "saved_ms": {
                    k: None if diff[k] is None else round(diff[k], 3) for k in ("content", "phrase", "onset", "last")
                },
                "new_gap_ms": round(diff["after_gap"], 3),
            }
        yield out


def main():
    plan = read(LOCK)
    if digest(LOCK) != REGISTRATION_SHA or plan != protocol():
        raise ValueError("Do not alter the frozen opening study")
    rows, other, dev = load("held"), load("held", "reuse"), load("development")
    negative = load("diagnostic")
    if any(
        (a.key, a.observed["speed"], a.tokens["text"]) != (b.key, b.observed["speed"], b.tokens["text"])
        for a, b in zip(rows, other, strict=True)
    ):
        raise ValueError("Mismatched cache intervention")
    if any(
        r.metrics["content_word_ms"] is not None
        and r.metrics["content_word_ms"] * RATE / 1000 >= time_blocks(r.blocks)[0][r.index] + r.blocks[r.index].samples
        for r in rows + other
    ):
        raise ValueError("A late ASR word cannot be translated with the content block")
    overlap = group_overlaps(dev, rows)
    if overlap["scenarios"] or overlap["replies"]:
        raise ValueError("Evaluation scenarios overlap development")
    outcomes = {}
    for name, spec in plan["drafts"].items():
        outcomes[name] = rollout(rows, plan, spec, other)
    records = "".join(encode(r) + "\n" for r in event_rows(rows, plan))
    report = {
        "registration_sha256": REGISTRATION_SHA,
        "generation": False,
        "fresh_asr_or_new_audio": False,
        "tokens_and_styles_changed_by_drafts": 0,
        "meaningful_audio_proxy": "later_of_unchanged_ASR_word_and_its_non_generic_phrase_onset",
        "excludes": [
            "prime",
            "input_ASR",
            "user_endpoint",
            "capture_polling",
            "hardware_player",
            "listener_evaluation",
        ],
        "change": "baseline_minus_simulated_ms",
        "retained_replay_order": True,
        "source_audit": {
            "preregistration_reference_unavailable": "first_party_tests",
            "verified_server_implementation": "https://github.com/ggml-org/llama.cpp/blob/b13718/tools/server/server-context.cpp#L5384-L5520",
            "published_test_for_this_backend_run": False,
        },
        "development_test_overlap": overlap,
        "baseline": original(rows),
        "rows_sha256": key(records),
        "drafts": outcomes,
        "alternatives": {name: compare(rows, c, plan) for name, c in alternative_arms(rows, plan).items()},
        "first_phrase_oracle_skips_conflicting_previews": sum(
            t.observed["renders"][0]["text"] != t.head["text"] for t in rows
        ),
        "negative_control": {
            "scheduling_n": len(negative),
            "triggered": {name: sum(bool(v) for v in draft(negative, spec)) for name, spec in plan["drafts"].items()},
        },
    }
    (DEST / "rows.jsonl").write_text(records)
    write_json(DEST / "results.json", report)
    print(json.dumps({name: arm["observed_matches"]["all_content_saved_ms"] for name, arm in outcomes.items()}))


if __name__ == "__main__":
    main()
