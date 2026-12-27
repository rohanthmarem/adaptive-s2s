from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from decode_opening_data import PANELS, ROOT, SOURCE, lines, read
from decode_word_audio import samples
from decode_word_clock import MS, dispatch, early_limit
from decode_word_data import DEST, PROTOCOL, replay_rows
from decode_word_study import ARMS, check_resources, percentile, protocol, sealed
from spoken_reasoning import digest, encode
from synthesis_schedule import key

FREEZE = "bc32411fd6553d846589394f817d9ceb7f3b4f8dbaad763568c90d83c892ce13"
REPORT = "3b5d1014e7e960340bba1d854e44ef5bf053b7ef1f7465aafd1f1d158932dd29"
LIMIT = 80 * MS
PERIOD = 32 * MS
DELAY_MS = (0, 8, 16, 24, 32, 64, 96)


def tick(at, phase, step):
    return phase - (phase - at) // step * step


@dataclass(frozen=True)
class Playback:
    starts: tuple
    gaps: tuple
    slack: int | None


@dataclass(frozen=True)
class Queue:
    requests: tuple
    sizes: tuple
    step: int
    estimate: int
    discount: int

    @classmethod
    def prepare(cls, trial, arm):
        reserve = arm == "one_frame_reserve"
        route = dispatch(trial, ARMS["exact" if reserve else arm])
        sizes = tuple(b.samples for b in route.blocks)
        requests = tuple(math.ceil(b.time * 24000) for b in route.blocks)
        floor = math.ceil(route.floor * 24000)
        discount = early_limit(sizes[0]) * MS
        if reserve and discount == PERIOD:
            floor = max(floor, requests[0])
            discount = 0
        return cls(requests, sizes, route.tick_ms * MS, floor, discount)

    def play(self, phase):
        start = max(tick(self.requests[0], phase, self.step), tick(self.estimate, phase, PERIOD) - self.discount)
        starts = [start]
        stop = start + self.sizes[0]
        gaps = []
        margins = []
        for at, length in zip(self.requests[1:], self.sizes[1:], strict=True):
            latest = phase + (stop + LIMIT - phase) // self.step * self.step
            margins.append(latest - at)
            starts.append(max(stop, tick(at, phase, self.step)))
            gaps.append(starts[-1] - stop)
            stop = starts[-1] + length
        return Playback(tuple(starts), tuple(gaps), min(margins, default=None))


def audio_id(audio, sizes, gaps):
    stream = sha256()
    cursor = 0
    for n, pause in zip(sizes, (0, *gaps), strict=True):
        if not 0 <= pause <= 24000 or n <= 0:
            raise ValueError("Invalid pause or block")
        stream.update(bytes(pause * 4))
        stream.update(audio[cursor : cursor + n])
        cursor += n
    if cursor != len(audio):
        raise ValueError("Recorded playback extent mismatch")
    return stream.hexdigest()


def read_queue(panel, trial, record):
    directory = SOURCE / PANELS["held"] / trial.observed["arm"]
    path = directory / (trial.key + ".wav")
    if digest(path) != trial.observed["pcm_sha256"] or key(trial.tokens["text"]) != record["reply_sha256"]:
        raise ValueError("Unmatched source recording")
    queues = {arm: Queue.prepare(trial, arm) for arm in ("current", "exact", "callback", "one_frame_reserve")}
    base = queues["current"]
    audio = memoryview(samples(path, sum(base.sizes)))
    if sha256(audio).hexdigest() != record["pcm_sha256"]:
        raise ValueError("Different waveform in replay")
    nominal = {arm: q.play(0) for arm, q in queues.items()}
    streams = {arm: audio_id(audio, queues[arm].sizes, v.gaps) for arm, v in nominal.items()}
    for arm, position in nominal.items():
        if (streams[arm] == streams["current"]) != (position.gaps == nominal["current"].gaps):
            raise ValueError("Output bytes do not match the pause schedule")
    word = trial.metrics["content_word_ms"]
    index = trial.index
    if panel == "held" and word is not None:
        delta = (nominal["current"].starts[index] - nominal["exact"].starts[index]) / MS
        if round(delta, 4) != record["exact"]["word_gain"]:
            raise ValueError("Independent word clock mismatch")
    offset = None if word is None else word * MS - nominal["current"].starts[index]
    return queues, index, offset, streams


def extrema(seq):
    return [round(min(seq), 4), round(max(seq), 4)]


def sweep(rows, arm):
    means, p95, equal, gaps, slack = [], [], [], [], []
    minimum = {}
    at_zero = None
    for phase in range(PERIOD):
        if phase % 128 == 0:
            check_resources()
        before, after, headroom = [], [], []
        identical = 0
        longest = 0
        for case, (queues, i, offset, _) in rows.items():
            base = queues["current"].play(phase)
            candidate = queues[arm].play(phase)
            identical += base.gaps == candidate.gaps
            if offset is not None:
                before.append(base.starts[i] + offset)
                after.append(candidate.starts[i] + offset)
            if candidate.slack is not None:
                headroom.append(candidate.slack)
                minimum[case] = min(candidate.slack, minimum.get(case, candidate.slack))
                longest = max(longest, *candidate.gaps)
        means.append((sum(before) - sum(after)) / len(before) / MS)
        p95.append((percentile(before, 0.95) - percentile(after, 0.95)) / MS)
        equal.append(identical)
        gaps.append(longest / MS)
        slack.append(min(headroom) / MS)
        if not phase:
            at_zero = identical
    return {
        "nominal_byte_equal_after_start_including_gaps": at_zero,
        "nominal_playback_set_sha256": key_digest(rows, arm),
        "identical_gap_pattern_turns_range": extrema(equal),
        "mean_word_gain_ms": extrema(means),
        "p95_word_gain_ms": extrema(p95),
        "max_gap_ms": extrema(gaps),
        "worst_continuation_slack_ms": extrema(slack),
        "multiblock_turns": len(minimum),
        "possible_gap_over_80ms_turns_at_extra_later_block_delay_ms": {
            str(d): sum(v < d * MS for v in minimum.values()) for d in DELAY_MS
        },
    }


def key_digest(rows, arm):
    return key(encode({case: v[-1][arm] for case, v in rows.items()}))


def study():
    if (
        digest(DEST / "results.json") != REPORT
        or digest(DEST / "held.jsonl") != read(DEST / "results.json")["ledger_sha256"]
    ):
        raise ValueError("Changed prior replay")
    if sealed(PROTOCOL, protocol(), False) != FREEZE:
        raise ValueError("Changed prior protocol")
    control = {r["id"]: r for r in lines(DEST / "held.jsonl")}
    evidence = {
        "post_hoc": True,
        "word_protocol": FREEZE,
        "word_results": REPORT,
        "sources": {
            str(p.relative_to(ROOT)): digest(p)
            for p in [Path(__file__).resolve(), ROOT / "tests/test_decode_word_slack.py"]
        },
        "callback_start_phase_samples": [0, PERIOD - 1],
        "gap_threshold_ms": 80,
        "risk": "any_block_any_phase_one_sided_independent_readiness_delay_after_first_block",
        "slack": "latest_callback_at_or_before_previous_end_plus_80ms_minus_block_readiness",
        "one_frame_reserve": "if_first_under_900ms_keep_original_32ms_grid_and_no_forecast_credit_then_use_original_fast_route_for_later_blocks",
        "pcm": "archived_float32_and_inserted_zero_samples_from_first_playable_sample",
        "live_device_tested": False,
        "panels": {},
    }
    for panel in ("held", "reuse"):
        rows = {r.key: read_queue(panel, r, control[r.key]) for r in replay_rows(panel)}
        if rows.keys() != control.keys():
            raise ValueError("Incomplete frozen replay")
        evidence["panels"][panel] = {
            arm: sweep(rows, arm) for arm in ("current", "exact", "callback", "one_frame_reserve")
        }
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("record", "verify"))
    stage = parser.parse_args().stage
    print(sealed(DEST / "slack.json", study(), stage == "record"))
