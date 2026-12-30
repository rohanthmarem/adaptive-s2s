from __future__ import annotations

from collections import Counter

from scripts.decode_d55 import NS, RATE, require, sha
from scripts.decode_d55.audit import chronology
from scripts.decode_d55.score import distribution
from scripts.reasoning_audio_repair.common import check_id

CAP = 28
TARGET_NS = 1_200_000_000
EMPTY = sha(b"")
OUTCOMES = ("zero_decline", "zero_revision", "zero_no_opening", "conditional_under_target", "conditional_miss")


def candidate(row):
    events, seal = row["updates"], row["sealed"]
    packets = {packet["samples"]: packet for packet in row["packets"]}
    require(events and len(packets) == len(row["packets"]), "missing or duplicate watermark")
    key = pending = opened_at = None
    opened = revoked = revisions = 0
    previous = row["origin"]
    for seq, event in enumerate(events, 1):
        stop, published = event["stop"], event["published"]
        require(event["sequence"] == seq and stop is (seq == len(events)), "update sequence")
        chronology(previous, published)
        previous = published
        lines = []
        for digest, complete in event["lines"]:
            require(complete is stop, "line completion")
            lines.append(check_id(digest))
        current = tuple(lines)
        if pending is not None and pending < min(seal, published):
            opened_at, pending = pending, None
            opened += 1
        if current != key:
            revisions += int(key is not None)
            revoked += int(opened_at is not None)
            key, pending, opened_at = current, None, None
        if stop:
            require(event["samples"] == row["samples"] and published >= seal, "invalid stop")
            continue
        packet = packets[event["samples"]]
        if packet["score"] is None:
            require(event["samples"] == row["samples"], "missing listener")
            continue
        check_id(packet["score"])
        chronology(packet["due"], packet["listener"])
        if opened_at is None and pending is None and any(line != EMPTY for line in current):
            pending = max(published, packet["listener"])
    require(opened == revoked + int(opened_at is not None), "candidate balance")
    return opened_at, dict(partials=len(events) - 1, opened=opened, revoked=revoked,
                           reopened=max(0, opened - 1), revisions=revisions,
                           unchanged_through_stop=int(opened_at is not None))


def project(request, decision, issue, complete, release, credit):
    chronology(0, credit, decision - request)
    chronology(0, request, decision, release)
    chronology(request, issue, complete, release)
    private = max(request, issue - credit) + complete - issue
    floor = max(decision - credit, private) + release - max(decision, complete)
    require(request <= floor <= release and release - floor <= credit, "invalid projected release")
    return floor


def opportunity(row):
    start, counts = candidate(row)
    reply, status = row["reply"], row["identity"]["status"]
    if status != "accepted":
        require(not reply["releases"] and not reply["frames"], "decline released audio")
        return counts, "zero_decline", {"gain_upper": 0}
    eof = row["origin"] + row["samples"] * NS // RATE
    request, steps = reply["request"], reply["steps"]
    require(1 <= len(steps) <= 192 and all(len(step) == 2 for step in steps) and reply["releases"],
            "empty or truncated reply")
    chronology(eof, row["sealed"], request, *(t for step in steps for t in step), reply["decision"])
    lead = 0 if start is None else request - start
    budget = steps[min(CAP, len(steps)) - 1][1] - request
    decision, issue, complete = (reply[k] - eof for k in ("decision", "issue", "complete"))
    actual = reply["releases"][0] - eof
    credit = min(lead, budget)
    floor = project(request - eof, decision, issue, complete, actual, credit)
    if start is None:
        outcome = "zero_revision" if counts["revoked"] else "zero_no_opening"
    else:
        outcome = "conditional_under_target" if floor < TARGET_NS else "conditional_miss"
    return counts, outcome, dict(actual=actual, approval=decision, private_complete=complete,
                                 available_lead=lead, credit_cap=budget, credit=credit,
                                 gain_upper=actual - floor, floor=floor, target_margin=TARGET_NS - floor)


def summarize(paths):
    marks, outcomes, clocks = zip(*paths, strict=True)
    counts = Counter(outcomes)
    fields = ("actual", "approval", "private_complete", "available_lead", "credit_cap",
              "credit", "gain_upper", "floor", "target_margin")
    opportunities = counts["conditional_under_target"] + counts["conditional_miss"]
    stats = {k: distribution([clock[k] for clock in clocks if k in clock]) for k in fields}
    stats["accepted_gain_upper"] = distribution([c["gain_upper"] for c in clocks if "actual" in c])
    return dict(all_paths=len(paths), accepted=len(paths) - counts["zero_decline"],
                zero_credit=sum(not c.get("credit", 0) for c in clocks),
                conditional_opportunities=opportunities, under_target=counts["conditional_under_target"],
                outcomes={k: counts[k] for k in OUTCOMES}, ns=stats,
                **{k: sum(mark[k] for mark in marks) for k in marks[0]})


def aggregate(rows):
    paths = [(r, opportunity(r)) for r in rows]
    groups = {}
    for group in ("all", "wait", "listen", "cold", "warm"):
        subset = [(r, p) for r, p in paths if group in (
            "all", r["arm"], "cold" if r["slot"] == 0 else "warm")]
        result = summarize([path for _, path in subset])
        result["declines_by_reason"] = dict(Counter(
            r["identity"]["status"] for r, _ in subset if r["identity"]["status"] != "accepted"))
        groups[group] = result
    total = groups["all"]
    require(total["accepted"] > 0, "no accepted denominator")
    decision = "optimistic_only" if total["under_target"] == total["accepted"] else "veto"
    return dict(groups=groups, decision=decision)
