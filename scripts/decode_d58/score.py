from __future__ import annotations

from fractions import Fraction
from math import floor
from statistics import median

from .integrity import require
from .policy import CLIP, VOCAB, permitted


ARMS = ("native", "clip", "full")
WIDTH = {"native": 0, "clip": CLIP, "full": VOCAB}
ORDER = (ARMS, ("full", "clip", "native"), ("clip", "full", "native"), ("native", "full", "clip"))
PAIRS = ((1, 2), (4, 3), (6, 5), (7, 8))
OFFER = 34
STEPS = OFFER - 1
TOTAL = 69
PROMPT = 44


def numbers(values, minimum=0):
    require(all(type(x) is int and x >= minimum for x in values), "invalid_counter")


def digest(key):
    require(type(key) is str and len(key) == 64 and all(c in "0123456789abcdef" for c in key), "invalid_digest")
    return key


def measured(row):
    arm, steps = row["arm"], row["steps_ns"]
    require(arm in ARMS and row["status"] == "accepted" and row["terminal"] == "stop", "native_refusal")
    numbers((row[k] for k in ("generated", "offer_after", "wall_ns", "cpu_ns", "decision_ns", "offer_ns")), 1)
    numbers((row["draft_vocab"], row["target_vocab"]))
    require(row["target_vocab"] == VOCAB and row["draft_vocab"] == WIDTH[arm]
            and row["generated"] == len(steps) == TOTAL and row["offer_after"] == OFFER, "native_extent")
    digest(row["identity_sha256"])
    digest(row["trajectory_sha256"])
    previous = 0
    for start, end in steps:
        numbers((start, end))
        require(previous <= start < end, "noncausal_pull")
        previous = end
    require(steps[OFFER - 1][1] <= row["offer_ns"] <= steps[OFFER][0]
            and previous <= row["decision_ns"] <= row["wall_ns"], "changed_schedule")
    checks = row["checks"]
    require(type(checks) is list and bool(checks) == (arm != "native"), "missing_checks")
    cursor = 1
    hits = matches = charged = wasted = 0
    shift = PROMPT
    costs = dict(draft_ns=0, verify_ns=0, draft_cpu_ns=0, verify_cpu_ns=0)
    for i, item in enumerate(checks):
        numbers((item["after"], item["shift"]), 1)
        numbers((item[k] for k in costs))
        require(item["after"] == cursor < OFFER and item["shift"] == shift and permitted(i, hits), "draft_schedule")
        match, used = item["match"], item["used"]
        require(type(match) is type(used) is bool and used == (match and cursor + 1 < OFFER), "unearned_bonus")
        require(0 < item["draft_ns"] and 0 < item["verify_ns"]
                and item["draft_ns"] + item["verify_ns"] <= steps[cursor][1] - steps[cursor][0], "unpaid_round")
        start = steps[cursor][0]
        cursor += 1 + used
        shift = 1 + used
        end = row["offer_ns"] if cursor == OFFER else steps[cursor][0]
        charged += end - start
        for key in costs:
            costs[key] += item[key]
        hits += used
        matches += match
        if not used:
            wasted += item["verify_ns"]
    count = len(checks)
    require(arm == "native" or cursor == OFFER or not permitted(count, hits), "premature_decline")
    first = steps[0][1]
    feedback = row["offer_ns"] - first
    require(0 <= charged <= feedback, "double_counted_round")
    return dict(arm=arm, attempts=count, matches=matches, hits=hits, singles=OFFER - cursor,
                debt=3 * count - 10 * hits, no_bonus_verify_ns=wasted, round_ns=charged,
                first_id_ns=first, feedback_ns=feedback, other_ns=feedback - charged,
                decoder_active_ns=sum(b - a for a, b in steps), disposal_ns=row["wall_ns"] - row["decision_ns"],
                offer_ns=row["offer_ns"], decision_ns=row["decision_ns"], wall_ns=row["wall_ns"],
                cpu_ns=row["cpu_ns"], **costs)


def project(native, candidate, tile):
    a, b = measured(native), measured(candidate)
    require(a["arm"] == "native" and b["arm"] != "native" and native["identity_sha256"] == candidate["identity_sha256"],
            "unmatched_projection")
    feedback = tile["head_eval"] - tile["request_to_first_id"]
    require(feedback > 0 and tile["request_to_decision"] >= tile["head_eval"], "feedback_extent")
    unit = Fraction(a["feedback_ns"], STEPS)
    ratio = b["round_ns"] / (unit * b["attempts"])
    setup = max(0, b["first_id_ns"] - a["first_id_ns"]) + max(0, b["other_ns"] - b["singles"] * unit)
    normalized = floor(feedback * (1 - (ratio * b["attempts"] + b["singles"]) / STEPS) - setup)
    gain = min(a["offer_ns"] - b["offer_ns"], normalized)
    whole = a["wall_ns"] - b["wall_ns"]
    decision = min(gain, whole)
    approval, ready = tile["request_to_decision"], tile["request_to_private_pcm"]
    shift = max(approval - decision, ready - gain) - max(approval, ready)
    added = max(0, b["cpu_ns"] - a["cpu_ns"])
    return b | dict(feedback_budget_ns=feedback, r=float(ratio), setup_ns=float(setup), normalized_gain_ns=normalized,
                    observed_head_difference_ns=a["offer_ns"] - b["offer_ns"], whole_difference_ns=whole,
                    head_credit_ns=gain, decision_credit_ns=decision, release_shift_ns=shift,
                    ready_ns=tile["end_to_ready"] + shift, last_release_ns=tile["end_to_last_release"] + shift,
                    projected_stall_ns=tile["projected_stall"], additional_cpu_ns=added,
                    request_cpu_ns=tile["request_cpu"] + added, turn_cpu_ns=tile["turn_cpu"] + added)


def summarize(arm, blocks, reference):
    pairs = []
    for block, (i, j) in zip(blocks, PAIRS, strict=True):
        base, tile = reference[i - 1], reference[j - 1]
        for row, index, label in ((base, i, "control"), (tile, j, "tiles")):
            require(row["index"] == index and row["variant"] == label and row["offer_after"] == OFFER,
                    "altered_d56_pair")
            numbers((row["ns"][k] for k in ("end_to_ready", "end_to_last_release", "request_cpu", "turn_cpu",
                                           "projected_stall")))
        p = project(block["native"], block[arm], tile["ns"])
        control = base["ns"]
        pairs.append(p | dict(control=i, tiles=j, delta_ns=p["ready_ns"] - control["end_to_ready"],
                              last_delta_ns=p["last_release_ns"] - control["end_to_last_release"],
                              request_control_ns=control["request_cpu"], turn_control_ns=control["turn_cpu"]))
    stats = dict(paired_median_ns=median(p["delta_ns"] for p in pairs),
                 median_ns=median(p["ready_ns"] for p in pairs), worst_delta_ns=max(p["delta_ns"] for p in pairs),
                 worst_last_delta_ns=max(p["last_delta_ns"] for p in pairs),
                 worst_stall_ns=max(p["projected_stall_ns"] for p in pairs))
    gates = dict(paired=stats["paired_median_ns"] <= -200_000_000, absolute=stats["median_ns"] <= 1_489_400_000,
                 all_earlier=stats["worst_delta_ns"] < 0, last_release=stats["worst_last_delta_ns"] <= 80_000_000,
                 stall=stats["worst_stall_ns"] == 0)
    for label, limit in (("request", 125), ("turn", 110)):
        candidate = sum(p[label + "_cpu_ns"] for p in pairs)
        control = sum(p[label + "_control_ns"] for p in pairs)
        require(control > 0, "missing_cpu")
        gates[label + "_cpu"] = 100 * candidate <= limit * control
        stats[label + "_cpu_delta_ns"] = candidate - control
        stats[label + "_cpu_headroom_ns"] = control * limit // 100 - candidate
    return dict(pairs=pairs, gates=gates, passed=all(gates.values()),
                failed=sorted(k for k, passed in gates.items() if not passed), **stats)


def assess(rows, reference):
    require(len(rows) == 12 and len(reference) == 8, "missing_turn")
    require([r["arm"] for r in rows] == [arm for block in ORDER for arm in block], "arm_order")
    require(len({r["identity_sha256"] for r in rows}) == 1, "changed_identity")
    for arm in ARMS:
        require(len({r["trajectory_sha256"] for r in rows if r["arm"] == arm}) == 1, "changed_trajectory")
    blocks = [{r["arm"]: r for r in rows[i:i + 3]} for i in range(0, len(rows), 3)]
    clip, full = (summarize(arm, blocks, reference) for arm in ("clip", "full"))
    return dict(clip=clip, full=full, native=[measured(b["native"]) for b in blocks], failed=clip["failed"],
                passed=clip["passed"], measured_candidate_audio=False, authorized=False,
                decision="screen_only" if clip["passed"] else "negative")
