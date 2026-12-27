from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from decode_opening_data import ROOT, lines, read
from decode_opening_report import summary
from decode_word_clock import (
    GENERIC,
    MS,
    cadence,
    dispatch,
    early_limit,
    forecast,
    guess,
)
from decode_word_data import DEST, PROTOCOL, replay_rows
from decode_word_slack import FREEZE, REPORT, key_digest, read_queue, sweep
from decode_word_study import ARMS, intervals, percentile, protocol, sealed
from spoken_reasoning import digest, encode
from synthesis_schedule import LEAD, key, percentiles

from inkling_duplex.phrases import PhraseSplitter

SLACK = "0872e2aa74da0965b175dec1c3deed830e31fd864b5ec7656a45c21c5256d68e"
VARIANTS = ("lexical_only", "known_long")


@dataclass(frozen=True)
class Decision:
    at: float
    phrase: str
    generic: bool
    duration: int | None

    def permit(self, variant):
        if variant not in VARIANTS:
            raise ValueError("Unknown playback policy")
        if not self.phrase:
            return False
        if not self.generic:
            return True
        return variant == "known_long" and self.duration is not None and early_limit(self.duration) > 32


def acknowledged(text):
    return bool(GENERIC.fullmatch(text) or LEAD.fullmatch(text))


def learn(development):
    lengths = {}
    for row in development:
        text = row.head["text"]
        if acknowledged(text):
            slot = text, row.observed["speed"]
            observed = row.blocks[0].samples
            lengths[slot] = min(lengths.get(slot, observed), observed)
    return lengths


def choose(events, end, speed, lengths):
    def decide(at, phrase):
        return Decision(at, phrase, acknowledged(phrase), lengths.get((phrase, speed)))

    splitter = PhraseSplitter()
    seen = []
    waiting = False
    for piece, at in events:
        seen.append(at)
        if not cadence(seen) or any(mark in piece for mark in ("<", ">", "\0")):
            return decide(at, "")
        if committed := splitter.feed(piece):
            return decide(at, committed[0])
        waiting = waiting or bool(splitter.preview())
        if not waiting and (candidate := guess(splitter.buffer)):
            return decide(at, candidate)
    return decide(end, next(iter(splitter.flush()), ""))


def describe(panel, records, lengths):
    rows = {}
    observations = {k: [] for k in VARIANTS}
    events = []
    for r in replay_rows(panel):
        queues, index, offset, streams = read_queue(panel, r, records[r.key])
        speed = r.observed["speed"]
        decision = choose(r.events, r.tokens["total_s"], speed, lengths)
        first = next(iter(forecast(r.events, r.tokens["total_s"])), None)
        if first and (decision.at, decision.phrase) != (first.start, first.text):
            raise ValueError("Routing followed a private dispatch")
        if decision.at > r.head["confirmed_s"]:
            raise ValueError("Late output clock selection")
        if (
            decision.duration is not None
            and r.head["text"] == decision.phrase
            and r.blocks[0].samples != decision.duration
        ):
            raise ValueError("Generic clip duration changed")
        for variant in VARIANTS:
            arm = "exact" if decision.permit(variant) else "current"
            queues[variant] = queues[arm]
            streams[variant] = streams[arm]
            route = dispatch(r, ARMS[arm])
            old, new = queues["current"].play(0), queues[variant].play(0)
            gain = (old.starts[index] - new.starts[index]) / MS
            before = (old.starts[index] + offset) / MS if offset is not None else None
            observations[variant].append((r.group, before, gain, route, arm == "exact"))
        rows[r.key] = (queues, index, offset, streams)
        events.append([r.key, decision.at, key(decision.phrase), decision.duration, decision.generic])
    results = {}
    for variant in VARIANTS:
        coverage = sweep(rows, variant)
        if coverage["identical_gap_pattern_turns_range"] != [len(rows), len(rows)] or key_digest(
            rows, variant
        ) != key_digest(rows, "current"):
            raise ValueError("Different post-start playback")
        items = observations[variant]
        matched = [(g, b, d) for g, b, d, _, _ in items if b is not None]
        base = [b for _, b, _ in matched]
        after = [b - d for _, b, d in matched]
        extra = [r.attempts > 0 for _, b, _, r, _ in items if b is not None]
        results[variant] = {
            "n": len(rows),
            "routed": sum(r[-1] for r in items),
            "issued": sum(r.attempts for _, _, _, r, _ in items),
            "accepted": sum(r.accepted for _, _, _, r, _ in items),
            "extra_worker_ms": round(mean(r.work_ms for _, _, _, r, _ in items), 3),
            "word_before_ms": percentiles(base),
            "word_after_ms": percentiles(after),
            "word_saved_ms": summary([d for _, _, d in matched]),
            "marginal_p95_saved_ms": round(percentile(base, 0.95) - percentile(after, 0.95), 3),
            "descriptive_cluster_intervals": intervals(matched),
            "all_phases": coverage,
            "mean_gain_after_added_ms_per_attempted_turn": {
                str(delay): round(mean(base) - mean(after) - delay * mean(extra), 3) for delay in (16, 32, 64)
            },
        }
    return {"route_events_sha256": key(encode(events)), "variants": results}


def report():
    if (
        digest(DEST / "slack.json") != SLACK
        or digest(DEST / "results.json") != REPORT
        or digest(DEST / "held.jsonl") != read(DEST / "results.json")["ledger_sha256"]
    ):
        raise ValueError("Upstream timing records changed")
    if sealed(PROTOCOL, protocol(), False) != FREEZE:
        raise ValueError("Prior protocol mismatch")
    changes = [
        name for name, expected in read(DEST / "slack.json")["sources"].items() if digest(ROOT / name) != expected
    ]
    if changes:
        raise ValueError("Changed playback code")
    lengths = learn(replay_rows("development"))
    records = {v["id"]: v for v in lines(DEST / "held.jsonl")}
    return {
        "source": SLACK,
        "implementation": {
            str(p.relative_to(ROOT)): digest(p)
            for p in (Path(__file__).resolve(), ROOT / "tests/test_decode_word_identity.py")
        },
        "post_hoc_same_held_turns": True,
        "selection": "after_observing_prior_gap_regressions",
        "known_long": "generic_only_if_development_first_clip_same_text_and_speed_at_least_900ms",
        "otherwise": "preserve_the_complete_original_schedule_for_short_or_unknown_generic_openers",
        "development_lengths": [[key(t), s, n] for (t, s), n in sorted(lengths.items())],
        "evidence": "fixed_archived_PCM_and_service_no_new_device_run",
        "panels": {panel: describe(panel, records, lengths) for panel in ("held", "reuse")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("record", "verify"))
    args = parser.parse_args()
    print(sealed(DEST / "identity.json", report(), args.stage == "record"))
