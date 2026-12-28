from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .gate import FRAME, QUIET_TARGET, Observation, classify, frontend_chunks

RATE = 16000
GRAPHS = ("frontend", "encoder", "adapter", "cross_kv", "decoder_kv")


def observations(turn, closed):
    frames = [Observation(*event) for event in turn["observations"]]
    first = turn["capture_first"]
    sample = 0
    voiced = quiet = prior_end = 0
    for frame, submitted in zip(frames, turn["submissions"], strict=True):
        cursor, size, begin, end, accepted = submitted
        if (
            not accepted or cursor != first + sample or frame.sample != sample + size
            or not prior_end <= frame.begin_ns <= frame.visible_ns <= begin <= end
            or frame.closed != (closed and frame is frames[-1])
            or frame.voiced != voiced + (frame.quiet == 0)
            or frame.quiet not in (0, quiet + 1)
            or (sample and size != FRAME)
            or (not sample and (frame.quiet or not FRAME <= size <= FRAME + 4801))
        ):
            raise ValueError("Unmatched VAD frame or PCM submission")
        sample, voiced, quiet, prior_end = frame.sample, frame.voiced, frame.quiet, end
    if not frames or sample != turn["trace"]["received"]:
        raise ValueError("Incomplete observation ledger")
    if closed:
        origin, due, began, entry, returned, drained = turn["clock_ns"]
        if (
            first != turn["first"] or first + sample != turn["stop"]
            or quiet != QUIET_TARGET
            or turn["last_voice"] != turn["stop"] - quiet * FRAME
            or not origin < due <= began <= frames[-1].begin_ns <= frames[-1].visible_ns <= entry
            or not entry <= prior_end <= returned <= drained
            or any(f.begin_ns < origin + (first + f.sample) * 10**9 // RATE for f in frames)
        ):
            raise ValueError("Invalid natural endpoint or observation clocks")
    return frames


def validate_cuts(turn, closed):
    updates = turn["updates"]
    if not turn["complete_trace"] or [u["stopping"] for u in updates] != [False] * turn["partials"] + [True] * closed:
        raise ValueError("Missing or extra native update")
    expected = []
    consumed = last = 0
    for op, start, end, _, _, n in turn["operations"]:
        if op == "push":
            if not 0 < n <= FRAME:
                raise ValueError("Invalid native push")
            consumed += n
            if consumed - last >= RATE:
                expected.append((consumed, start, end, False))
                last = consumed
        elif op == "flush":
            expected.append((consumed, start, end, True))
    if consumed != turn["trace"]["consumed"]:
        raise ValueError("Incorrect native sample count")
    chunks = 0
    for (cut, start, end, stopping), update in zip(expected, updates, strict=True):
        a, b, cpu_start, cpu_end = update["ns"]
        if (
            cut != update["samples"] or stopping != update["stopping"] or not start <= a < b <= end
            or cpu_end < cpu_start or (not stopping and b - a >= 10**9)
        ):
            raise ValueError("Changed one-second native grid or invocation clocks")
        chunks += sum(event[0] == 0 for event in update["events"])
        if chunks != frontend_chunks(cut):
            raise ValueError("Unexpected native chunk boundary")
        if any(not cpu_start <= event[3] <= event[4] <= cpu_end for event in update["events"]):
            raise ValueError("Native CPU outside update")


@dataclass(frozen=True)
class Opportunity:
    action: str
    wait_ns: int
    before_close: bool
    ambiguous: bool
    lost: bool
    merge: bool
    credit_ns: int
    frontend_ns: int
    first: bool


def project(turn, closed):
    frames = observations(turn, closed)
    validate_cuts(turn, closed)
    opportunities = []
    for i, update in enumerate(turn["updates"]):
        if update["stopping"]:
            continue
        cut = update["samples"]
        begin, end = update["ns"][:2]
        decision = classify(frames, cut, begin)
        merge = decision.merges(cut)
        boundary = frames[-1].visible_ns
        before = closed and end <= boundary
        if not update["events"]:
            raise ValueError("Missing native partial work")
        ambiguous = closed and update["events"][-1][2] <= boundary < end
        lost = (before or ambiguous) and (merge or decision.at_ns >= boundary)
        cpu = frontend = 0
        if merge:
            stop = turn["updates"][-1]
            if (
                not closed or not stop["stopping"] or decision.sample != stop["samples"]
                or not {0, 1}.issubset(e[0] for e in stop["events"])
                or not {1, 3, 4}.issubset(e[0] for e in update["events"])
            ):
                raise ValueError("Missing matched frontend, encoder or decoding work")
            for stage, _, _, a, b, _ in update["events"]:
                if stage == 0:
                    frontend += b - a
                elif not before and not ambiguous:
                    cpu += b - a
        opportunities.append(Opportunity(
            decision.action, decision.at_ns - begin, before, ambiguous, lost, merge, cpu, frontend, i == 0,
        ))
    if sum(p.merge for p in opportunities) > 1:
        raise ValueError("More than one terminal opportunity per capture")
    return opportunities


def summarize(groups):
    attempts = [p for group in groups for p in group]
    return {
        "captures": len(groups),
        "partials": len(attempts),
        "first": sum(p.first for p in attempts),
        "actions": dict(Counter(p.action for p in attempts)),
        "wait_gt_32ms": sum(p.wait_ns > 32_000_000 for p in attempts),
        "before_visible_close": sum(p.before_close for p in attempts),
        "close_inside_return_bracket": sum(p.ambiguous for p in attempts),
        "at_risk_preclose": sum(p.lost for p in attempts),
        "possible_merges": sum(p.merge for p in attempts),
        "no_extra_chunk": sum(p.action in ("coalesce", "closed") and not p.merge for p in attempts),
        "superseded_endpoints": sum(any(p.credit_ns > 0 for p in group) for group in groups),
        "superseded_first": sum(p.first and p.credit_ns > 0 for p in attempts),
        "frontend_excluded_ns": sum(p.frontend_ns for p in attempts),
        "non_frontend_cpu_ns": sum(p.credit_ns for p in attempts),
    }


def gates(counts, worker_ns):
    if not 0 <= counts["non_frontend_cpu_ns"] <= worker_ns or worker_ns <= 0:
        raise ValueError("Invalid CPU denominator")
    return {
        "minimum_endpoints": counts["superseded_endpoints"] >= 5,
        "minimum_worker_cpu": counts["non_frontend_cpu_ns"] * 50 >= worker_ns,
        "preclose_coverage": counts["at_risk_preclose"] == 0,
    }
