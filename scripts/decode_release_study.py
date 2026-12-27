from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from statistics import mean, median

from decode_opening_data import group_overlaps, load, read
from decode_opening_report import average, interval, summary
from decode_release_bank import bank, ledger, pcm_digest
from decode_release_cases import audit
from decode_release_data import CONTOUR, DEST, PROTOCOL, REPEATS, cases, sources
from decode_release_replay import BANKS, MODES, ON_DEMAND, SHORT, Profile, Proxy, UnsafeSpeech, phrases, simulate
from spoken_reasoning import digest, encode, write_json
from synthesis_schedule import percentiles

DEFAULT = Profile()
PANELS = ("development", "held", "diagnostic", "transfer", *REPEATS, "reuse")
SWEEP = (0.16, 0.24, 0.32, 0.40, 0.48, 0.60, SHORT, 0.90)
BOOTSTRAP = {"seed": 17329, "replicates": 3000, "ci": [0.025, 0.975]}
SOURCES = {
    "prefix_latency": "https://arxiv.org/abs/1911.02750",
    "lookahead_quality": "https://arxiv.org/abs/2009.02035",
    "prosody": "https://arxiv.org/abs/2603.06444",
    "duration": "https://www.isca-archive.org/interspeech_2022/liu22u_interspeech.html",
    "short_inputs": "https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md",
    "punctuation": "https://www.unicode.org/reports/tr29/tr29-47.html",
}


def analogues():
    with CONTOUR.open() as file:
        matches = [
            r
            for r in csv.DictReader(file)
            if r["key"] in {"short-00-af_heart", "short-01-af_heart"} and r["arm"] == "fixed"
        ]
    samples = [int(r["samples"]) for r in matches]
    seconds = [float(r["wall_ms"]) / 1000 for r in matches]
    if len(samples) != 2 or median(samples) / 24000 != SHORT or round(median(seconds), 6) != ON_DEMAND:
        raise ValueError("Unmatched archived one-word control")
    return [{k: r[k] for k in ("key", "text", "engine_speed", "samples", "wall_ms")} for r in matches]


def design():
    fit = Proxy.learn(load("development"))
    practice = list(cases("development", fit))
    return {
        "task": "off_path_release_on_recorded_greedy_Q2_LoRA_token_arrivals",
        "origins": sources(),
        "prior": {
            "punctuation_preview": "f09293d",
            "window_reuse_quiet_heads": "83f3378",
            "independent_verified_drafts": "55ff33d",
            "metal_smoke": "856f396_not_run",
            "word_caps": [4, 6, 8, 10],
            "prior_held_results_known": True,
            "add_prior_gains": False,
            "new_inference_or_audio": False,
        },
        "panels": {
            "development": "31_fixed_existing_Q2_scenarios_development_only",
            "held": "89_existing_unmodified_Q2_turns_already_seen_in_prior_work",
            "diagnostic": "24_scheduling",
            "transfer": "150_streamed_Q2_replies_on_75_numeric_minimal_pairs_no_voice_observer",
            "q2_streamed": "same_79_held_control_prompts_349MiB_no_voice_observer",
            "q4_append": "same_79_held_control_prompts_1024MiB_no_voice_observer",
            "reuse": "same_held_turns_on_archived_16_slot_cold_cache_no_added_savings",
        },
        "selection": "freeze_before_scoring_new_release_policy_on_non_development",
        "unit": "request_without_prime_endpoint_ASR_or_hardware_audio",
        "primary": "lead",
        "control": "current",
        "arms": list(MODES) + list(BANKS),
        "bank_scope": "held_and_diagnostic_only_confirmed_whole_first_block_exact_speed",
        "bank": ledger(bank(practice)),
        "bank_cost": {
            "read_ms_after_confirmation": 2,
            "pace_cap_ms": 112,
            "horizon": "440ms_plus_8_observed_token_steps",
        },
        "paired": "first_software_player_signal_onset_saved_ms_positive_is_earlier",
        "fallback": "count_unsafe_as_missing_and_zero_gain_report_valid_pairs",
        "timing": {
            "measured": ["recorded_model_pieces", "arrivals", "observed_current_render_and_playout_if_available"],
            "simulated": [
                "all_alternative_clocks",
                "changed_phrase_render_duration",
                "new_clip_onsets",
                "completion",
                "gaps",
            ],
            "first_block_onset_offset": "reuse_matched_reference_or_development_median",
            "body_cost": "charge_entire_measured_first_render_again_when_only_interjection_removed",
            "new_clips": "least_squares_on_59_development_segments_and_separate_one_word_analogue",
            "development_coefficients": asdict(fit),
            "not_measured_on_detached_words": analogues(),
            "private_misses": "charge_full_job_when_started",
            "conditional_on_standalone_duration_s": [0.24, 0.48],
            "bounded_decline": "discard_unsuitable_render_and_charge_lost_worker_time",
            "profile": asdict(Profile()),
            "short_reference_sweep_s": list(SWEEP),
            "service_sweep_s": [0.080, ON_DEMAND, 0.250, 0.375],
            "stress": asdict(Profile(service=0.375, rest_scale=1.5, onset_extra=0.080)),
            "phases_ms": list(range(32)),
        },
        "support": {
            "minimum_mean_saved_ms": 50,
            "paired_lower_bound_ms_above": 0,
            "no_new_gaps_ms": 80,
            "no_lost_text": True,
            "no_delayed_lower_bound_on_first_substantive_word": True,
            "no_new_listener_or_acoustic_quality_claims": True,
        },
        "bootstrap": BOOTSTRAP | {"unit": "scenario_resampled_with_replacement_all_rows_together"},
        "stress_suite": "manual_development_limits_all_four_chunkings_per_input_not_human_ratings",
        "research": SOURCES,
    }


def test_one(item, proxy, arm, profile=DEFAULT, entries=None):
    return simulate(item.tokens, item.speed, item.reference, proxy, arm, profile, entries)


def pairs(panel, items, proxy, arm, profile=DEFAULT, entries=None):
    measured, failures = [], []
    for item, base in items:
        try:
            result = test_one(item, proxy, arm, profile, entries)
        except UnsafeSpeech:
            failures.append(item.key)
            continue
        x, y = base.positions(), result.positions()
        forced = None
        if result.detached and result.word_offset > 0 and item.aligned is not None:
            forced = y["anchor_block"] - item.aligned
        delta = {
            "onset": x["onset"] - y["onset"],
            "commit": 1000 * (base.commit - result.commit),
            "request": 1000 * (base.request - result.request),
            "end": x["end"] - y["end"],
            "gap": y["gap"],
            "new_gap": x["gap"] <= 80 < y["gap"],
            "service": 1000 * (base.service - result.service),
            "bound": forced,
            "aligned": x["anchor_block"] - y["anchor_block"]
            if not result.changed and item.aligned is not None
            else None,
            "pcm": None,
        }
        if result.hit:
            entry = entries[(phrases(result.jobs)[0], item.speed)]
            delta["pcm"] = pcm_digest(panel, item.key) == entry.sha256
        measured.append((item, base, result, delta))
    return measured, failures


def phase_sweep(paired):
    gains, extra = [], []
    for phase in range(32):
        clocks = [(b.positions(phase), r.positions(phase)) for _, b, r, _ in paired]
        gains.append(mean(b["onset"] - r["onset"] for b, r in clocks))
        extra.append(sum(b["gap"] <= 80 < r["gap"] for b, r in clocks))
    return {
        "mean_gain_range_ms": [round(min(gains), 3), round(max(gains), 3)],
        "new_gap_turn_range": [min(extra), max(extra)],
    }


def counts(paired, failures):
    gains = [d["onset"] for _, _, _, d in paired]
    forced = [d["bound"] for _, _, _, d in paired if d["bound"] is not None]
    return {
        "valid": len(gains),
        "failed": len(failures),
        "mean_saved_ms": average(gains + [0] * len(failures)),
        "detached": sum(r.detached for _, _, r, _ in paired),
        "declined": sum(r.declined for _, _, r, _ in paired),
        "new_gaps_gt80": sum(d["new_gap"] for _, _, _, d in paired),
        "body_lower_bound_n": len(forced),
        "body_starts_after_original_word": sum(v > 0 for v in forced),
        "mean_end_saved_ms": average([d["end"] for _, _, _, d in paired]),
    }


def summary_arm(paired, failures, detailed):
    observed = counts(paired, failures)
    effects = [d for _, _, _, d in paired]
    status = {
        **observed,
        "failures": failures,
        "changed_boundaries": sum(r.changed for _, _, r, _ in paired),
        "nonpunctuated_first": sum(phrases(r.jobs)[0][-1].isalnum() for _, _, r, _ in paired),
        "cancelled_renders": sum(r.cancellations for _, _, r, _ in paired),
        "later_gt_80": sum(v["onset"] < -80 for v in effects),
        "gap_gt80": sum(v["gap"] > 80 for v in effects),
        "longest_gap_ms": round(max(v["gap"] for v in effects), 3),
        "onset_ms": percentiles([r.positions()["onset"] for _, _, r, _ in paired]),
        "onset_saved_ms": summary([v["onset"] for v in effects]),
        "commit_saved_ms": summary([v["commit"] for v in effects]),
        "mean_service_saved_ms": average([v["service"] for v in effects]),
    }
    if detailed:
        status.update(
            onset_bootstrap=interval([(item.group, d["onset"]) for item, _, _, d in paired], BOOTSTRAP),
            stable_aligned_saved_ms=summary([v["aligned"] for v in effects]),
            detached_onset_saved_ms=summary([d["onset"] for _, _, r, d in paired if r.detached]),
            earliest_body_minus_original_word_ms=summary([v["bound"] for v in effects]),
            callbacks=phase_sweep(paired),
            cached=sum(v["pcm"] is not None for v in effects),
            pcm_mismatch=sum(v["pcm"] is False for v in effects),
            suites={
                s: counts([r for r in paired if r[0].suite == s], [])
                for s in sorted({i.suite for i, _, _, _ in paired})
            },
        )
    return status


def service_grid(items, proxy):
    rows = []
    for duration in SWEEP:
        for service in (0.08, ON_DEMAND, 0.250, 0.375):
            profile = Profile(duration=duration, service=service)
            pair, failed = pairs("held", items, proxy, "lead", profile)
            rows.append({"duration": duration, "service": service, **counts(pair, failed)})
    for arm in ("lead", "immediate", "bounded"):
        for profile in (
            Profile(service=0.375, rest_scale=1.5, onset_extra=0.080),
            Profile(duration=0.40),
            Profile(duration=0.24),
            Profile(miss_drain=0),
        ):
            pair, failed = pairs("held", items, proxy, arm, profile)
            rows.append({"mode": arm, "profile": asdict(profile), **counts(pair, failed)})
    return rows


def panel_result(panel, model, entries):
    prepared = [(item, test_one(item, model, "current")) for item in cases(panel, model)]
    if not prepared:
        raise ValueError("No test data")
    arms = MODES + (BANKS if panel in ("held", "diagnostic") else ())
    data = {}
    ledger_rows = {}
    for arm in arms:
        matched, failures = pairs(panel, prepared, model, arm, entries=entries)
        detailed = panel == "held" or arm in ("lead", "bounded", *BANKS)
        data[arm] = summary_arm(matched, failures, detailed)
        if panel == "held" and arm in ("lead", "bounded", *BANKS, "guarded", "current", "min1", "cap4"):
            for item, base, result, values in matched:
                row = ledger_rows.setdefault(
                    item.key,
                    {
                        "case": item.key,
                        "group": item.group,
                        "baseline_ms": round(base.positions()["onset"], 3),
                        "original_aligned_ms": item.aligned,
                    },
                )
                row[arm] = {
                    "saved": round(values["onset"], 3),
                    "gap": round(values["gap"], 3),
                    "commit_saved": round(values["commit"], 3),
                    "end_saved": round(values["end"], 3),
                    "detached": result.detached,
                    "changed": result.changed,
                    "hit": result.hit,
                }
                if values["bound"] is not None:
                    row[arm]["body_bound_ms"] = round(values["bound"], 3)
    result = {"n": len(prepared), "groups": len({x.group for x, _ in prepared}), "arms": data}
    if panel == "held":
        result["duration_grid"] = service_grid(prepared, model)
    return result, list(ledger_rows.values())


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("develop", "freeze", "held", "verify"))
    parser.add_argument("--sha256")
    args = parser.parse_args()
    manifest = design()
    model = Proxy.learn(load("development"))
    training = list(cases("development", model))
    entries = bank(training)
    if args.stage == "develop":
        report, _ = panel_result("development", model, entries)
        print(
            encode(
                {"bank": manifest["bank"]["slots"], "dev": {k: v["mean_saved_ms"] for k, v in report["arms"].items()}}
            )
        )
        return
    if args.stage == "freeze":
        if PROTOCOL.exists() and digest(PROTOCOL) != key_bytes(manifest):
            raise ValueError("Cannot replace a frozen design")
        if not PROTOCOL.exists():
            write_json(PROTOCOL, manifest)
        print(digest(PROTOCOL))
        return
    if not args.sha256 or args.sha256 != digest(PROTOCOL) or encode(read(PROTOCOL)) != encode(manifest):
        raise ValueError("Frozen design drift")
    overlap = group_overlaps(load("development"), load("held"))
    if overlap["scenarios"] or overlap["replies"]:
        raise ValueError("Cross-split overlap")
    out = {
        "protocol_sha256": args.sha256,
        "overlap": overlap,
        "safety": {n: audit(n) for n in ("current", "cap2", "cap4", "min1", "guarded", "lead")},
        "panels": {},
    }
    rows = []
    for panel in PANELS:
        data, record = panel_result(panel, model, entries)
        rows.extend(record)
        out["panels"][panel] = data
        print(panel, data["n"], {k: v["mean_saved_ms"] for k, v in data["arms"].items()}, flush=True)
    raw = "".join(encode(r) + "\n" for r in rows)
    path = DEST / "held.jsonl"
    summary_file = DEST / "results.json"
    if args.stage == "held" and not path.exists():
        path.write_text(raw)
    if raw != path.read_text() or len(rows) != 89:
        raise ValueError("Held ledger drift")
    out["held_sha256"] = digest(path)
    if args.stage == "held" and not summary_file.exists():
        write_json(summary_file, out)
    if encode(out) != encode(read(summary_file)):
        raise ValueError("Summary drift")
    print(digest(summary_file))


def key_bytes(value):
    from hashlib import sha256

    return sha256((json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n").encode()).hexdigest()


if __name__ == "__main__":
    run()
