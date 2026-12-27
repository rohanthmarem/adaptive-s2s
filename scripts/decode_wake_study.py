from __future__ import annotations

import argparse
import gc
import os
from time import monotonic, process_time

from decode_opening_data import LOCK, ROOT, audit, read
from decode_release_guard import sample
from decode_wake_clock import PERIOD, capture, observed
from decode_wake_live import diff
from decode_wake_queue import MIN_SAMPLES
from decode_wake_score import report
from decode_word_data import DEST as WORD
from decode_word_data import OLD, replay_rows
from decode_word_study import BOOT, sealed
from spoken_reasoning import digest, encode, write_json
from synthesis_schedule import key

DEST = ROOT / "experiments/decode/wake"
FREEZE = DEST / "protocol.json"
RAW = ROOT / "out/decode/wake"
PANELS = {"development": 31, "held": 89, "reuse": 89}


def protocol():
    if audit() != read(LOCK)["inputs"]:
        raise ValueError("Token, alignment or voice records differ from opening controls")
    historical = read(WORD / "protocol.json")["source"]["previous"]["release"]
    if any(digest(OLD / k) != v for k, v in historical.items()):
        raise ValueError("Earlier split controls changed")
    if digest(WORD / "protocol.json") != "bc32411fd6553d846589394f817d9ceb7f3b4f8dbaad763568c90d83c892ce13":
        raise ValueError("Changed word registration")
    scripts = ROOT / "scripts"
    paths = [
        *(scripts / f"decode_wake_{s}.py" for s in ("clock", "guard", "live", "queue", "score", "study")),
        ROOT / "tests/test_decode_wake.py",
        *(ROOT / "src/inkling_duplex" / f"{s}.py" for s in ("engine", "live", "turns", "speech", "llm", "phrases")),
        *(
            scripts / f"decode_{s}.py"
            for s in (
                "word_study",
                "word_data",
                "word_audio",
                "opening_data",
                "opening_clock",
                "release_guard",
            )
        ),
        *(scripts / s for s in ("synthesis_schedule.py", "guard_spoken_reasoning.py", "synthesis_focus_guard.py")),
        *(WORD / s for s in ("identity.json", "cost.json", "protocol.json", "results.json", "held.jsonl")),
        *(OLD / s for s in historical),
        LOCK,
        LOCK.parent / "smoke.json",
    ]
    return {
        "sources": {str(p.relative_to(ROOT)): digest(p) for p in paths},
        "proposed_live_diff": key(diff()),
        "prior_results_known": True,
        "panels": PANELS,
        "repeat": "reuse_same_89_different_recording_with_20_phrase_hits_no_pooling",
        "primary": "held_poll32_to_wake32_same_independent_mic_and_speaker_periods",
        "secondary": ["poll32_to_poll8", "poll32_to_wake8", "poll8_to_wake8"],
        "offer": "notify_owner_only_if_first_confirmed_clip_long_keep_mic_priority_cut_before_cancel_on_barge",
        "threshold_samples": MIN_SAMPLES,
        "clock": {
            "input_ms": 32,
            "output_samples": PERIOD,
            "shared_epoch": "virtual_request_using_archived_confirmed_publication_times",
            "measured": "real_converse_and_MicSource_closures_with_paced_callback_invocations_and_recorded_ready_audio",
            "timed": "first_publication_minus_64ms_until_later_of_last_publication_or_content_plus_128ms",
            "remaining": "drain_already_enqueued_PCM_without_waiting",
            "excluded": [
                "new_inference",
                "real_mic",
                "device_buffering",
                "DAC",
                "endpoint_latency",
                "contention_from_models",
            ],
            "order": "sha256_owner_1_panel_id_independent_phases_rotate_arm_order_after_each_event",
            "pairing": "same_pieces_phrases_PCM_ready_schedule_mic_and_output_phase",
            "retention": "first_complete_record_per_turn_including_late_callbacks_no_latency_filter",
        },
        "target": "archived_nongeneric_ASR_word_in_confirmed_block_at_actual_callback_entry_plus_in_buffer_offset",
        "missing": "exclude_only_absent_or_outside_block_from_word_metrics_retain_all_PCM",
        "additional": "observed_output_sample_index_of_same_anchor",
        "benefit_ms": "control_minus_candidate_positive_earlier_tie_within_1ms_for_wall_0_for_samples",
        "gates": [
            "ordered_confirmed_PCM_and_post_start_bytes_including_all_gaps_identical",
            "paired_wall_mean_lower_cluster_95_positive",
            "marginal_p95_and_worst_paired_word_no_more_than_one_8ms_period_later",
            "pass_synthetic_mic_first_revision_held_and_slow_cancel_tests",
        ],
        "negative": [
            "short_head",
            "blocked_cancel_original_cut_order",
            "filler_only",
            "disabled_wake",
            "stale_publication",
        ],
        "diagnostic_after_measurement": "all_30_detached_leads_and_7_positive_body_bounds_read_from_prior_ledger",
        "bootstrap": BOOT,
        "references": [
            "https://arxiv.org/abs/2607.23204",
            "https://files.portaudio.com/docs/v19-doxydocs/writing_a_callback.html",
            "https://python-sounddevice.readthedocs.io/en/latest/api/streams.html",
            "https://docs.python.org/3/library/threading.html#condition-objects",
            "https://developer.apple.com/library/archive/technotes/tn2169/_index.html",
        ],
    }


def batch(rows, panel, folder):
    began = monotonic()
    added = 0
    for row in rows:
        path = folder / (row.key + ".json")
        if path.exists():
            continue
        if monotonic() - began > 22 or process_time() > 1.75 or added >= 15:
            break
        if sample()["available"] < 6144:
            raise SystemExit("Available memory fell below 6 GiB")
        raw = capture(panel, row)
        write_json(path, raw)
        observed(panel, row, raw)
        added += 1
        gc.collect()
    return {"added": added, "total": len(list(folder.glob("*.json"))), "expected": len(rows)}


def analyze(rows, panel, folder, sha, create):
    if {p.stem for p in folder.glob("*.json")} != {row.key for row in rows}:
        raise ValueError("Incomplete or extraneous callbacks")
    ledger = []
    for row in rows:
        path = folder / (row.key + ".json")
        result = observed(panel, row, read(path))
        ledger.append(
            {
                "id": row.key,
                "group": row.group,
                "long": row.blocks[0].samples >= MIN_SAMPLES,
                "raw": digest(path),
                "observed": result,
            }
        )
    summary = report(ledger, panel)
    data = "".join(encode(entry) + "\n" for entry in ledger)
    target = DEST / f"{panel}.jsonl"
    if create and not target.exists():
        target.write_text(data)
    if target.read_text() != data:
        raise ValueError("Callback measurements differ from committed ledger")
    result = {"protocol": sha, "ledger": digest(target), **summary}
    return sealed(DEST / f"{panel}.json", result, create)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "batch", "record", "verify"])
    parser.add_argument("panel", choices=PANELS, nargs="?")
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if os.environ.get("WAKE_GUARD") != str(os.getpid()):
        parser.error("Use decode_wake_guard.py")
    sha = sealed(FREEZE, protocol(), args.stage == "freeze")
    if args.stage == "freeze":
        print(sha)
        return
    if not args.panel or sha != args.sha256:
        parser.error("Specify a panel and the frozen protocol digest")
    rows = replay_rows(args.panel)
    if len(rows) != PANELS[args.panel]:
        raise ValueError("Missing turns")
    folder = RAW / sha / args.panel
    if args.stage == "batch":
        print(encode(batch(rows, args.panel, folder)))
    else:
        print(analyze(rows, args.panel, folder, sha, args.stage == "record"))


if __name__ == "__main__":
    main()
