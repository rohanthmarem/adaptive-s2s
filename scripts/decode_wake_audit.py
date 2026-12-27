from __future__ import annotations

import argparse
from pathlib import Path

from decode_opening_data import lines, read
from decode_wake_score import changes, stats
from decode_wake_study import DEST, FREEZE
from decode_word_study import sealed
from spoken_reasoning import digest


def contrast(rows, candidate):
    control = "poll32"
    on_time = []
    eligible = []
    all_sample_shifts = []
    same = 0
    for row in rows:
        a, b = (row["observed"][name] for name in (control, candidate))
        if not (a["late"] or b["late"]):
            on_time.append(row)
        if row["long"]:
            eligible.append(row)
        if a["playback"] != b["playback"]:
            continue
        same += 1
        shifts = {x - y for x, y in zip(a["starts"], b["starts"], strict=True)}
        if len(shifts) != 1:
            raise ValueError("Playback identity does not imply a uniform shift")
        all_sample_shifts.append(shifts.pop() / 24)
    groups = sorted({r["group"] for r in rows})
    deleted = [changes([r for r in rows if r["group"] != g], control, candidate)["word_wall_saved_ms"] for g in groups]
    clean = changes(on_time, control, candidate)
    return {
        "identical_after_start_all_samples_even_if_alignment_missing": same,
        "identical_turns_every_sample_saved_ms": stats(all_sample_shifts),
        "identical_turns_with_any_sample_later": sum(v < 0 for v in all_sample_shifts),
        "eligible_handoff_before_ms": stats(r["observed"][control]["handoff_us"] / 1000 for r in eligible),
        "eligible_handoff_after_ms": stats(r["observed"][candidate]["handoff_us"] / 1000 for r in eligible),
        "no_full_period_miss_only": {"turns": len(on_time), "word_wall_saved_ms": clean["word_wall_saved_ms"]},
        "leave_one_scenario_out_mean_ms": stats(r["mean"] for r in deleted),
        "leave_one_scenario_out_p95_gain_ms": stats(r["p95_shift"] for r in deleted),
    }


def audit(panel):
    source = DEST / f"{panel}.json"
    path = DEST / f"{panel}.jsonl"
    result = read(source)
    if digest(path) != result["ledger"] or digest(FREEZE) != result["protocol"]:
        raise ValueError("Changed callback ledger or protocol")
    rows = lines(path)
    if len({r["id"] for r in rows}) != len(rows) or len(rows) != result["n"]:
        raise ValueError("Unexpected trial count")
    return {
        "result": digest(source),
        **{name: contrast(rows, name) for name in ("wake32", "wake8")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["record", "verify"])
    data = {
        "post_hoc": True,
        "full_period_miss": "any_measured_output_callback_late_by_its_own_buffer_period_in_either_lane",
        "track": "same_PCM_at_same_playback_grid_offsets_including_inter_block_silence",
        "script": digest(Path(__file__)),
        "panels": {panel: audit(panel) for panel in ("held", "reuse")},
    }
    print(sealed(DEST / "sensitivity.json", data, parser.parse_args().stage == "record"))
