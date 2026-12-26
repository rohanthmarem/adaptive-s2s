from __future__ import annotations

from collections import Counter

from decode_opening_checks import check_rollback
from decode_opening_clock import DEFER, LAUNCH, MIN_LONG, shift
from decode_opening_data import LOCK, audit, load
from decode_opening_draft import MAX_DRAFT, MIN_GROUPS, MIN_SHARE, proposals, verify_clock, verify_trace
from decode_opening_policy import heads
from spoken_reasoning import ROOT, digest, write_json

REGIMES = {"comma": ("Oh", ","), "early": ("Oh",), "receipt": ("Got",)}
EXTRA = 40
ROLLBACK = 10
PAPERS = {
    "verification": "https://proceedings.mlr.press/v202/leviathan23a.html",
    "spoken_delay": "https://www.isca-archive.org/interspeech_2019/lala19_interspeech.html",
    "implicit_confirmation": "https://developers.google.com/assistant/conversation-design/confirmations",
    "acknowledgements": "https://developers.google.com/assistant/conversation-design/acknowledgements",
    "prediction": "https://arxiv.org/abs/2506.15556",
    "hybrid_support": "https://github.com/ggml-org/llama.cpp/blob/b13718/src/llama-arch.cpp#L1537-L1561",
    "conditional_enable": "https://github.com/ggml-org/llama.cpp/blob/b13718/src/llama-context.cpp#L200-L215",
    "rollback": "https://github.com/ggml-org/llama.cpp/blob/b13718/src/llama-memory-recurrent.cpp#L188-L244",
    "first_party_tests": "https://github.com/ggml-org/llama.cpp/blob/b13718/tests/test-recurrent-state-rollback.cpp",
}


def draft_table(rows, trigger):
    return {trigger: proposals(rows, len(trigger))[trigger]}


def draft_development(rows, trigger):
    table = draft_table(rows, trigger)
    design = {"after": list(trigger), "draft": list(table[trigger])}
    for held_out in (False, True):
        matches = Counter()
        effects = []
        for row in rows:
            if held_out:
                others = [other for other in rows if other.group != row.group]
                table = {k: v for k, v in proposals(others, len(trigger)).items() if k == trigger}
            v = verify_trace(row, table, len(trigger))
            if v:
                matches[v.accepted] += 1
            value = shift(row, verify_clock(row, v, EXTRA, ROLLBACK))["content"]
            if value is not None:
                effects.append(value)
        design["leave_one_group_out" if held_out else "fit"] = {
            "accepted_piece_counts": {str(k): v for k, v in sorted(matches.items())},
            "n": len(effects),
            "all_aligned_mean_saved_ms": round(sum(effects) / len(effects), 3),
        }
    return design


def protocol():
    dev = load("development")
    return {
        "created_utc_date": "2026-12-26",
        "source_revision": "5db02d1",
        "study": "counterfactual_replay_no_new_inference",
        "inputs": audit(),
        "scripts": {
            name: digest(ROOT / "scripts" / f"decode_opening_{name}.py")
            for name in ("policy", "draft", "clock", "data", "checks")
        },
        "prior": {
            "speech_replay": "83f3378",
            "opening_silence_policy": "615203e",
            "existing_preview": "punctuation_only",
            "cache_route": "separate_measured_reuse_arm",
            "no_addition_of_published_cache_or_trim_gains": True,
        },
        "partition": {
            "source": "experiments/synthesis/stream_protocol.json",
            "selection": "development",
            "test": "held",
            "negative_control": "diagnostic",
            "group": "scenario",
            "previously_published": True,
            "previous_aggregate_known": True,
            "new_audio": False,
        },
        "primary": {
            "name": "comma",
            "trigger": "actual_initial_pieces",
            "model": "Q2_resident_LoRA1_greedy",
            "extra_verification_ms_over_one_serial_step": EXTRA,
            "additional_rollback_ms_if_any_rejected": ROLLBACK,
            "outcome": "paired_mean_request_to_aligned_content_saved_ms",
            "valid": "all_aligned_even_if_not_triggered",
            "missing": "exclude_and_show_all_content_phrase",
            "confirmation": "unchanged_words_speed_and_measured_phrase_durations",
            "clock": "preserve_first_step_then_coalesce_accepted_pieces_plus_one_correct_token",
            "timing_guard": "fixed_serial_worker_costs_and_event_lags_replay_32ms_player",
            "worst_case": "every_draft_rejected_at_first_piece",
            "oracle": "all_drafted_pieces_correct_on_same_activations",
            "deployment": False,
        },
        "selection": {
            "min_distinct_groups": MIN_GROUPS,
            "conditional_piece_share": MIN_SHARE,
            "longest_prefix_up_to": MAX_DRAFT,
            "rounds_per_reply": 1,
            "primary_rationale": [
                "lower_development_rejection_than_early",
                "positive_held_group_development_replay",
                "more_headroom_than_receipt_after_accounting_for_punctuation_preview",
            ],
        },
        "drafts": {arm: draft_development(dev, trigger) for arm, trigger in REGIMES.items()},
        "alternatives": {
            "verified_phrase": {
                "table": heads((r.group, r.tokens["pieces"], r.head["text"]) for r in dev),
                "miss_cost_ms": 250,
                "miss_sensitivity_ms": [0, 375],
                "launch_ms": round(LAUNCH * 1000),
                "limit_shorter_than_ms": round(MIN_LONG * 1000),
            },
            "implicit_confirmation": {
                "opener": "Got it,",
                "max_defer_ms": round(DEFER * 1000),
                "require": "confirmed_repetition_of_a_supported_slot",
            },
            "oracles_only": [
                "all_generic_separate_blocks_removed",
                "got_it_only_removed",
                "true_four_piece_prefill",
                "exact_first_phrase_after_first_piece",
            ],
        },
        "budget_sensitivity": {
            "extra_ms": [0, 20, 40, 60, 80, 100, 120, 160, 200],
            "rollback_ms": [10, 50],
            "player_phase_ms": [0, 31, 1],
            "gap_ms": 80,
            "stress_all_misses_ms": [160, 50],
        },
        "bootstrap": {"replicates": 5000, "seed": 539, "unit": "scenario", "ci": [0.025, 0.975]},
        "rollback_fixture_depth_counts": {str(k): v for k, v in check_rollback().items()},
        "real_rollback_tested": False,
        "new_asr_or_listener_judgments": False,
        "sources": PAPERS,
    }


if __name__ == "__main__":
    if LOCK.exists():
        raise SystemExit("A frozen opening plan already exists")
    write_json(LOCK, protocol())
    print(LOCK, digest(LOCK))
