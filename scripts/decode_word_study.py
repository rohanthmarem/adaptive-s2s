from __future__ import annotations

import argparse
import random
from collections import defaultdict
from dataclasses import asdict, replace
from statistics import mean

from decode_opening_data import group_overlaps, load, read
from decode_opening_report import average, summary
from decode_release_cases import audit
from decode_release_data import cases
from decode_release_guard import sample
from decode_release_replay import Proxy
from decode_release_study import key_bytes
from decode_word_audio import survey
from decode_word_clock import MS, Plan, compare, dispatch, forecast
from decode_word_data import DEST, PROTOCOL, SCENES, inputs, replay_rows
from spoken_reasoning import digest, encode, write_json
from synthesis_schedule import key, percentiles

PRIMARY = Plan(predict=True, tick_ms=8, continuation=True)
TRIM = replace(PRIMARY, edges=True, tail=True)
ARMS = {
    "current": Plan(),
    "callback": Plan(tick_ms=8),
    "forecast_16": replace(PRIMARY, tick_ms=16),
    "forecast_32": replace(PRIMARY, tick_ms=32),
    "exact": PRIMARY,
    "head_only": replace(PRIMARY, edges=True),
    "tail_only": replace(PRIMARY, tail=True),
    "quiet_without_forecast": Plan(tick_ms=8, edges=True, tail=True),
    "quiet": TRIM,
    "uncapped": replace(PRIMARY, cap=False),
    "force_miss": replace(PRIMARY, force_miss=True),
    "pessimistic": replace(PRIMARY, launch_ms=12, drain_ms=32),
    "long_cancel": replace(PRIMARY, launch_ms=12, drain_ms=96),
    "blocked_worker": replace(PRIMARY, drain_ms=250),
}
EXTRA_SLOW = {
    "prior_hold_192": Plan(hold_ms=192),
    "forecast_and_hold_64": replace(PRIMARY, hold_ms=64),
    "forecast_and_hold_192": replace(PRIMARY, hold_ms=192),
    "ignore_cadence": replace(PRIMARY, speed_gate=False),
}
SWEEP = {
    "exact",
    "forecast_32",
    "callback",
    "quiet",
    "pessimistic",
    "long_cancel",
    "uncapped",
    "quiet_without_forecast",
}
BOOT = {"unit": "scenario_group", "replicates": 3000, "seed": 613721, "ci": [0.025, 0.975]}
SOURCES = {
    "lookahead": "https://arxiv.org/abs/2009.02035",
    "private_speculation": "https://arxiv.org/abs/2506.15556",
    "reduction": "https://onnx.ai/onnx/operators/onnx__ReduceMean.html",
    "abort": "https://onnxruntime.ai/docs/api/python/api_summary.html#onnxruntime.RunOptions.terminate",
    "buffer": "https://portaudio.com/docs/latency.html",
    "pause_naturalness": "https://www.isca-archive.org/speechprosody_2024/chan24_speechprosody.html",
    "ambiguity": "https://pubmed.ncbi.nlm.nih.gov/15773705/",
}


def protocol():
    return {
        "source": inputs(),
        "design": "off_path_counterfactual_private_complete_phrase_forecast_on_public_tokens",
        "priors": "earlier_aggregate_and_release_results_known_no_new_panel",
        "clocks": {
            "start": "request_after_prime",
            "omitted": ["ASR", "endpoint", "mic_queue", "device_latency", "contention"],
            "observed": ["token_arrivals", "confirmed_text", "serial_voice_service", "software_anchor_offsets", "PCM"],
            "replayed": ["all_candidate_schedules", "private_abort", "output_callback", "transport_gaps"],
            "on_match": "same_elapsed_render_and_notification_no_publication_before_observed_confirmation",
            "on_miss": "one_worker_cancel_at_divergence_charge_drain_shift_all_later_blocks_for_residual_debt",
            "work": "extra_worker_occupation_including_cancellation_not_CPU_time",
            "cadence": "observed_prefix_only_switch_output_at_first_release_preserve_input_block",
            "safety_limit_ms_by_duration_s": {"under_0.9": 32, "under_1.12": 64, "long": 128},
            "slow_eligibility": "first_piece_ge_800ms_or_median_step_ge_90ms_or_stall_ge_240ms",
            "slow_policy": "when_first_piece_ge_800ms_shift_prediction_to_body_only_after_confirmed_acknowledgment",
            "conditional_added_time_ms_per_attempted_turn": [16, 32, 64],
            "fixed_phases_ms": [0, 31, 1],
        },
        "primary": "exact",
        "reference": "current",
        "metric": "paired_first_nongeneric_aligned_word_start_ms_control_minus_candidate",
        "p95": "difference_in_marginal_p95_same_aligned_trials_linear_interpolation",
        "missing": "exclude_absent_or_out_of_content_block_word_anchors_keep_all_phrase_times",
        "quality": "same_ordered_confirmed_blocks_required_no_new_ASR_or_voice_render",
        "scorecard": [
            "mean_gain_cluster_interval_lower_gt_zero",
            "marginal_p95_gain_gt_zero",
            "marginal_p95_gain_cluster_interval_lower_gt_zero",
            "no_new_gap_gt80_any_phase",
            "no_word_delay_gt80_nominal",
            "same_ordered_PCM",
        ],
        "secondary_only": {
            "quiet": "first_start_or_interphrase_at_complete_buffer_only_no_internal_lexical_cuts",
            "max_quiet_peak_exclusive": 0.001,
            "join_delta_exclusive": 0.0001,
            "max_head_ms": 64,
            "max_tail_ms": 80,
            "edge_guard_ms": 12,
            "min_remaining_combined_pause_ms": 120,
            "acoustic_or_word_quality_established": False,
            "alignment": "translate_archived_anchor_clamp_to_playable_start_count_clamps_no_retranscription",
        },
        "panels": {
            "development": 31,
            "held": 89,
            "reuse": "same_89_old_cold_cache_independent_recording",
            "diagnostic": "24_scheduling",
            "slow": "6_Q4_earlier_public_replies",
            "token_only": "150_numeric_replies_no_acoustic_clock_no_audio_gain_estimate",
        },
        "phase_sweep": sorted(SWEEP),
        "bootstrap": BOOT,
        "arms": {k: asdict(v) for k, v in ARMS.items()},
        "slow_only": {k: asdict(v) for k, v in EXTRA_SLOW.items()},
        "references": SOURCES,
    }


def percentile(seq, q):
    values = sorted(seq)
    at = q * (len(values) - 1)
    lower = int(at)
    return values[lower] + (at - lower) * (values[min(lower + 1, len(values) - 1)] - values[lower])


def intervals(grouped):
    groups = defaultdict(list)
    for name, before, gain in grouped:
        groups[name].append((before, before - gain))
    rng = random.Random(BOOT["seed"])
    blocks = list(groups.values())
    means, tails = [], []
    for _ in range(BOOT["replicates"]):
        sample_pairs = [v for b in rng.choices(blocks, k=len(blocks)) for v in b]
        a, b = zip(*sample_pairs, strict=True)
        means.append((sum(a) - sum(b)) / len(a))
        tails.append(percentile(a, 0.95) - percentile(b, 0.95))
    return {
        "groups": len(groups),
        "mean_ci95": [round(percentile(means, q), 3) for q in BOOT["ci"]],
        "p95_ci95": [round(percentile(tails, q), 3) for q in BOOT["ci"]],
    }


def phase_range(prepared, plan):
    by_phase = defaultdict(list)
    for phase in range(32):
        items = [compare(r, route, plan, q, phase) for r, q, route in prepared]
        aligned = [v for v in items if v["word"] is not None]
        old = [v["word_before"] for v in aligned]
        new = [v["word_before"] - v["word"] for v in aligned]
        by_phase["mean_word_gain_ms"].append(average([v["word"] for v in aligned]))
        by_phase["p95_word_gain_ms"].append(round(percentile(old, 0.95) - percentile(new, 0.95), 3))
        by_phase["new_gaps_gt80"].append(sum(v["old_gap"] <= 80 < v["gap"] for v in items))
        by_phase["max_gap_ms"].append(round(max(v["gap"] for v in items), 3))
        by_phase["worst_word_gain_ms"].append(round(min(v["word"] for v in aligned), 3))
    return {name: [min(seq), max(seq)] for name, seq in by_phase.items()}


def score(clips, name, plan, detailed, resample):
    prepared = [(r, q, dispatch(r, plan)) for r, q in clips]
    changes = [compare(r, route, plan, q) for r, q, route in prepared]
    matched = [
        (r.group, v["word_before"], v["word"])
        for (r, _, _), v in zip(prepared, changes, strict=True)
        if v["word"] is not None
    ]
    before = [w for _, w, _ in matched]
    result = [w - g for _, w, g in matched]
    gain = [g for _, _, g in matched]
    old_audio = [r.metrics["onset_ms"] for r, _, _ in prepared]
    new_audio = [w - v["onset"] for w, v in zip(old_audio, changes, strict=True)]
    attempts = [d for _, _, d in prepared if d.attempts]
    boundaries = [(q, v) for (_, q, _), v in zip(prepared, changes, strict=True) if v["head"] or v["tail"]]
    identical = sum(
        q.retained(v["head"], v["tail"]) == q.signature for (_, q, _), v in zip(prepared, changes, strict=True)
    )
    if not plan.edges and not plan.tail and identical != len(clips):
        raise ValueError("PCM identity failure")
    raw = {
        "word_ms": percentiles(result),
        "word_saved_ms": summary(gain),
        "p95_word_saved_ms": round(percentile(before, 0.95) - percentile(result, 0.95), 3),
        "all_phrase_saved_ms": summary([v["phrase"] for v in changes]),
        "audible_ms": percentiles(new_audio),
        "mean_audible_saved_ms": average([v["onset"] for v in changes]),
        "mean_end_saved_ms": average([v["final"] for v in changes]),
        "delay_gt80": sum(g < -80 for g in gain),
        "unchanged_recorded_blocks": identical,
        "gap_ms": percentiles(v["gap"] for v in changes),
        "longest_gap_ms": round(max(v["gap"] for v in changes), 3),
        "new_gaps_gt80": sum(v["old_gap"] <= 80 < v["gap"] for v in changes),
        "gaps_gt80": sum(v["gap"] > 80 for v in changes),
        "total_max_gaps_ms": round(sum(v["gap"] for v in changes), 3),
        "issued": sum(d.attempts for d in attempts),
        "initiated_turns": len(attempts),
        "accepted": sum(d.accepted for d in attempts),
        "continuations": sum(d.target for d in attempts),
        "mean_extra_worker_ms": average([d.work_ms for _, _, d in prepared]),
        "max_worker_debt_ms": round(max(d.debit_ms for _, _, d in prepared), 3),
    }
    if boundaries:
        raw["edge_replay"] = {
            "word_clock_clamped_at_playback": sum(v["uncertain_cut"] for v in changes),
            "heads": sum(v["head"] > 0 for _, v in boundaries),
            "tails": sum(v["tail"] > 0 for _, v in boundaries),
            "max_candidate_removed_peak": max(q.removed_peak for q, _ in boundaries),
            "max_candidate_jump": max(q.jump for q, _ in boundaries),
            "min_pause_after_cut_ms": min(
                ((q.pause_samples - v["tail"]) / MS for q, v in boundaries if v["tail"]), default=None
            ),
        }
    if detailed:
        raw["callback_extrema"] = phase_range(prepared, plan)
    if name in ("exact", "quiet"):
        raw["word_gain_by_position_ms"] = {
            label: summary(
                [v["word"] for (r, _, _), v in zip(prepared, changes, strict=True) if bool(r.index) == after]
            )
            for label, after in (("within_first", False), ("after_separate_lead", True))
        }
        tried = [bool(d.attempts) for (_, _, d), v in zip(prepared, changes, strict=True) if v["word"] is not None]
        raw["extra_delay_per_attempted_turn_ms"] = {}
        for delay in (16, 32, 64):
            delayed = [v + t * delay for v, t in zip(result, tried, strict=True)]
            raw["extra_delay_per_attempted_turn_ms"][str(delay)] = {
                "mean_gain": round(mean(before) - mean(delayed), 3),
                "p95_gain": round(percentile(before, 0.95) - percentile(delayed, 0.95), 3),
            }
    if resample:
        raw["cluster_bootstrap"] = intervals(matched)
    if name == "current" and (
        any(gain) or any(v["old_gap"] != v["gap"] or v["onset"] or v["phrase"] or v["final"] for v in changes)
    ):
        raise ValueError("Reference playback mismatch")
    return raw, [(d, v) for (_, _, d), v in zip(prepared, changes, strict=True)]


def check_resources():
    if sample()["available"] < 6144:
        raise SystemExit("Available memory fell below six GiB")


def panel_result(panel):
    clips = [(row, survey(panel, row)) for row in replay_rows(panel)]
    data = {
        "n": len(clips),
        "groups": len({r.group for r, _ in clips}),
        "missing_alignment": [r.key for r, _ in clips if r.metrics["content_word_ms"] is None],
        "pcm_set_sha256": key(encode(sorted((r.key, q.signature) for r, q in clips))),
        "arms": {},
    }
    ledger = [
        {
            "id": r.key,
            "group": r.group,
            "suite": r.suite,
            "reply_sha256": key(r.tokens["text"]),
            "pcm_sha256": q.signature,
            "word_before_ms": r.metrics["content_word_ms"],
            "content_block": r.index,
        }
        for r, q in clips
    ]
    for name, plan in (ARMS | (EXTRA_SLOW if panel == "slow" else {})).items():
        check_resources()
        raw, detail = score(
            clips, name, plan, name in SWEEP, panel == "held" and name in ("exact", "quiet", "forecast_32", "callback")
        )
        if panel == "held" and name == "exact":
            raw["scorecard"] = {
                "mean_lower_positive": raw["cluster_bootstrap"]["mean_ci95"][0] > 0,
                "p95_improved": raw["p95_word_saved_ms"] > 0,
                "p95_lower_positive": raw["cluster_bootstrap"]["p95_ci95"][0] > 0,
                "no_new_long_gap": raw["callback_extrema"]["new_gaps_gt80"][1] == 0,
                "no_word_delay_over_80ms": raw["delay_gt80"] == 0,
                "unchanged_audio_blocks": raw["unchanged_recorded_blocks"] == len(clips),
            }
        data["arms"][name] = raw
        if name in ("exact", "quiet"):
            for record, (route, c), (_, q) in zip(ledger, detail, clips, strict=True):
                record[name] = {
                    "tries": route.attempts,
                    "matched": route.accepted,
                    "target": route.target,
                    "word_gain": None if c["word"] is None else round(c["word"], 4),
                    "onset_gain": round(c["onset"], 4),
                    "gap": round(c["gap"], 4),
                    "gap_before": round(c["old_gap"], 4),
                    "head_samples": c["head"],
                    "tail_samples": c["tail"],
                }
                if name == "quiet":
                    record[name]["retained_pcm_sha256"] = q.retained(c["head"], c["tail"])
    data["outside_content_block"] = [
        r["id"] for r in ledger if r["word_before_ms"] is not None and r["exact"]["word_gain"] is None
    ]
    return data, ledger


def transfer():
    entries = list(cases("transfer", Proxy.learn(load("development"))))
    proposals = [
        forecast(zip(item.tokens["pieces"], item.tokens["token_times"], strict=True), item.tokens["total_s"])
        for item in entries
    ]
    return {
        "n": len(entries),
        "groups": len({r.group for r in entries}),
        "attempts": sum(map(len, proposals)),
        "exact_previews": sum(p.exact for ps in proposals for p in ps),
        "voice_or_word_clock": False,
    }


def sealed(path, value, create):
    if create and not path.exists():
        write_json(path, value)
    if encode(read(path)) != encode(value):
        raise ValueError(f"Frozen file differs {path.name}")
    return digest(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("develop", "freeze", "held", "verify"))
    parser.add_argument("--sha256")
    args = parser.parse_args()
    check_resources()
    spec = protocol()
    if args.stage == "develop":
        print(encode(panel_result("development")[0]))
        return
    if args.stage == "freeze":
        print(sealed(PROTOCOL, spec, True))
        return
    if not args.sha256 or key_bytes(spec) != args.sha256 or sealed(PROTOCOL, spec, False) != args.sha256:
        raise ValueError("Protocol digest mismatch")
    report = {
        "protocol_sha256": args.sha256,
        "panels": {},
        "transfer": transfer(),
        "overlap": group_overlaps(load("development"), load("held")),
        "unchanged_boundary_failures": audit("current"),
        "private_forecast_changes_boundaries": False,
        "new_audio_or_live_execution": False,
    }
    held = []
    for panel in SCENES:
        data, rows = panel_result(panel)
        report["panels"][panel] = data
        if panel == "held":
            held = rows
        print(panel, data["n"], data["arms"]["exact"]["word_saved_ms"], flush=True)
    if report["panels"]["held"]["pcm_set_sha256"] != report["panels"]["reuse"]["pcm_set_sha256"]:
        raise ValueError("Different recorded PCM on the independent reuse pass")
    check_resources()
    ledger = DEST / "held.jsonl"
    raw = "".join(encode(r) + "\n" for r in held)
    create = args.stage == "held"
    if create and not ledger.exists():
        ledger.write_text(raw)
    if ledger.read_text() != raw or len(held) != 89:
        raise ValueError("Word ledger changed")
    report["ledger_sha256"] = digest(ledger)
    print(sealed(DEST / "results.json", report, create))


if __name__ == "__main__":
    main()
