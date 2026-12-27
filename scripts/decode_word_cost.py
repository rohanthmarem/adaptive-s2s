from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean

from decode_opening_data import ROOT, lines, read
from decode_opening_report import summary
from decode_word_clock import MS, dispatch
from decode_word_data import DEST, PROTOCOL, replay_rows
from decode_word_identity import choose, learn
from decode_word_slack import FREEZE, REPORT, read_queue, sweep
from decode_word_study import PRIMARY, intervals, percentile, protocol, sealed
from spoken_reasoning import digest
from synthesis_schedule import percentiles

IDENTITY = "7eeb488faccc3b4bb73ff4f9d1cd0b566b76fcb2d66d91b701b674f14c2ac35f"


def compare(panel, lengths, control, expected):
    rows = {}
    benefits, service, attempts = [], [], []
    for trial in replay_rows(panel):
        clocks, index, offset, streams = read_queue(panel, trial, control[trial.key])
        gate = choose(trial.events, trial.tokens["total_s"], trial.observed["speed"], lengths)
        active = gate.permit("known_long")
        reference = "callback" if active else "current"
        candidate = "exact" if active else "current"
        clocks["matched"] = clocks[reference]
        streams["matched"] = streams[reference]
        rows[trial.key] = clocks, index, offset, streams
        if offset is None:
            continue
        base = clocks[reference].play(0).starts[index]
        altered = clocks[candidate].play(0).starts[index]
        benefits.append((trial.group, (base + offset) / MS, (base - altered) / MS))
        route = dispatch(trial, PRIMARY) if active else None
        service.append(route.work_ms if route else 0)
        attempts.append(route.attempts if route else 0)
    phases = sweep(rows, "matched")
    original = [v for _, v, _ in benefits]
    altered = [v - gain for _, v, gain in benefits]
    gain = [v[-1] for v in benefits]
    if (
        percentiles(altered) != expected["word_after_ms"]
        or phases["nominal_playback_set_sha256"] != expected["all_phases"]["nominal_playback_set_sha256"]
    ):
        raise ValueError("Unmatched clocks or non-identical playback")
    issued = sum(n > 0 for n in attempts)
    return {
        "same_gate_callback_only_ms": percentiles(original),
        "same_gate_callback_only_phases": phases,
        "with_forecast_ms": percentiles(altered),
        "difference_ms": summary(gain),
        "marginal_p95_gain_ms": round(percentile(original, 0.95) - percentile(altered, 0.95), 3),
        "descriptive_cluster_intervals": intervals(benefits),
        "aligned_turns_with_attempts": issued,
        "aligned_attempts": sum(attempts),
        "mean_wrong_proposal_worker_ms_per_aligned_turn": round(mean(service), 3),
        "break_even_if_only_one_added_cost_is_charged": {
            "ms_per_attempted_turn": round(sum(gain) / issued, 3),
            "ms_per_attempt": round(sum(gain) / sum(attempts), 3),
            "fraction_of_cancelled_worker_time_on_critical_path": round(sum(gain) / sum(service), 4),
        },
    }


def report():
    source = DEST / "identity.json"
    prior = read(source)
    if digest(source) != IDENTITY or any(digest(ROOT / name) != h for name, h in prior["implementation"].items()):
        raise ValueError("Identity evidence differs")
    slack = DEST / "slack.json"
    if digest(slack) != prior["source"] or any(digest(ROOT / name) != h for name, h in read(slack)["sources"].items()):
        raise ValueError("Different playback audit")
    if (
        sealed(PROTOCOL, protocol(), False) != FREEZE
        or digest(DEST / "results.json") != REPORT
        or digest(DEST / "held.jsonl") != read(DEST / "results.json")["ledger_sha256"]
    ):
        raise ValueError("Different forecast evidence")
    lengths = learn(replay_rows("development"))
    records = {r["id"]: r for r in lines(DEST / "held.jsonl")}
    return {
        "post_hoc": True,
        "source": IDENTITY,
        "script": digest(Path(__file__)),
        "gate": "known_long",
        "contrast": "same_routing_and_playback_period_with_vs_without_private_rendering",
        "cost": "incremental_unmodelled_contention_not_total_cancelled_worker_time",
        "panels": {
            p: compare(p, lengths, records, prior["panels"][p]["variants"]["known_long"]) for p in ("held", "reuse")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("record", "verify"))
    print(sealed(DEST / "cost.json", report(), parser.parse_args().stage == "record"))
