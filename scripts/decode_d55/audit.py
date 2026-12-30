from __future__ import annotations

from collections import Counter

from . import NS, OUTPUT, PERIOD, RATE, TICK, digest, pin, read, require
from .guard import preceding, read_stage
from .inventory import schedule
from .receipts import recover
from .score import distribution, end_of_input, evaluate, score_pair, stalls
from .shadow import ELIGIBLE, LIMIT


def chronology(*times):
    require(all(type(v) is int for v in times) and list(times) == sorted(times), "chronology")


def callbacks(row):
    end = end_of_input(row)
    events = row["updates"]
    eligible = {}
    require(sorted(e["sequence"] for e in events) == list(range(1, len(events) + 1)), "callback sequence")
    for event in events:
        seq, n = event["sequence"], event["samples"]
        require(0 < n <= row["samples"] and (n == row["samples"] or n % TICK == 0),
                "callback samples")
        i = (n - 1) // TICK
        packet = row["packets"][i]
        chronology(packet[2], event["start"], event["end"], packet[3], event["published"], row["closed"])
        if n == row["samples"]:
            require(event["score"] is None and event["drained"] is None, "endpoint leaked")
            continue
        chronology(packet[4], event["score"], packet[5])
        ready = max(event["published"], event["score"])
        if seq in ELIGIBLE and ready <= end:
            eligible[seq] = event
        if event["drained"] is not None:
            require(seq in ELIGIBLE, "unapproved refresh")
            chronology(ready, event["drained"], row["finish_begin"])
    return eligible


def draft_trace(row):
    eligible = callbacks(row)
    evidence = row["draft"]
    if row["arm"] == "stock":
        require(not any(evidence[k] for k in ("work", "streams", "prefix", "observations", "winner")),
                "stock activity")
        return
    end = end_of_input(row)
    watermark = max(([r["samples"], seq] for seq, r in eligible.items()), default=None)
    require(evidence["watermark"] == watermark, "latest eligible")
    observed = {}
    previous = (0, 0)
    for obs in evidence["observations"]:
        seq = obs["sequence"]
        event = eligible[seq]
        key = (obs["samples"], seq)
        require(key > previous and event["samples"] == key[0] and
                obs["ready"] == max(event["published"], event["score"]) and seq not in observed,
                "revision order")
        chronology(obs["ready"], event["drained"], obs["observed"], obs["rendered"], obs["applied"])
        observed[seq] = obs
        previous = key
    owners = {r["stream"]: r for r in evidence["streams"]}
    require(len(owners) == len(evidence["streams"]) <= 4, "lease count")
    count, per_tick = Counter(), Counter()
    last = row["origin"]
    for part in evidence["work"]:
        seq = part["stream"]
        a, b, deadline = part["start"], part["end"], part["deadline"]
        chronology(last, a, b, row["sealed"])
        last = b
        if part["kind"] == "render":
            require((a, b) == (observed[seq]["observed"], observed[seq]["rendered"]), "render clock")
        if part["kind"] != "step":
            continue
        active = observed[seq]
        chronology(active["applied"], a)
        slack = 25_000_000 if count[seq] else 50_000_000
        require(active["valid"] and seq in owners and (deadline - row["origin"]) % PERIOD == 0 and
                slack <= deadline - a <= PERIOD and part["ordinal"] in (0, count[seq] + 1), "draft step")
        count[seq] += 1
        per_tick[deadline] += 1
    require(set(count) == set(owners) and max(count.values(), default=0) <= LIMIT
            and max(per_tick.values(), default=0) <= 2, "step cap")
    winner = evidence["winner"]
    if winner is not None:
        newest = next(reversed(observed))
        require(winner in owners and not owners[winner]["superseded"] and winner == next(reversed(owners)) and
                list(previous) == watermark and observed[newest]["applied"] <= end
                and observed[newest]["valid"] and not any(
                    r["changed"] and (r["samples"], seq) > (observed[winner]["samples"], winner)
                    for seq, r in observed.items()) and
                (owners[winner]["status"] != "special" or owners[winner]["terminal_at"] > end), "draft expiry")


def final_trace(row):
    reply = row["reply"]
    generated = reply["request"] is not None
    require(row["leases"] == len(row["draft"]["streams"]) + int(generated), "lease balance")
    if not generated:
        require(not reply["work"] and not reply["steps"] and not reply["prefix"]
                and row["identity"]["status"] != "accepted", "unserved")
        return
    start = reply["request"]
    chronology(row["closed"], start, reply["steps"][0][0], reply["steps"][-1][1],
               reply["decision"], start + reply["wall"], row["end"])
    require(pin(reply["route"]) == row["identity"]["route"] and 1 <= reply["prompt_size"] <= 224,
            "request identity")
    for i, work in enumerate(reply["work"]):
        if work["start_ns"] is not None:
            chronology(work["issued_ns"], work["start_ns"], work["end_ns"], reply["wall"])
        if work["released"]:
            chronology(start + work["end_ns"], reply["releases"][i], row["end"])
    if row["identity"]["status"] == "accepted":
        require(all(w["released"] for w in reply["work"]) and
                len(reply["work"]) == len(reply["releases"]) and
                reply["issue"] == start + reply["work"][0]["issued_ns"] and
                reply["complete"] == start + reply["work"][0]["end_ns"] and
                reply["stall"] == stalls(reply["releases"], reply["frames"]), "delivery clocks")
        chronology(reply["decision"], reply["releases"][0], reply["releases"][-1], row["end"])


def validate(row, source, previous):
    end = end_of_input(row)
    stages, last = row["asr"]["stages"], row["packets"][-1]
    require(row["samples"] == source["stop"] - source["start"] and
            row["identity"]["input"] == source["float32"] and row["retained"] <= 64 * 2**20 and
            row["cpu"] >= row["capture_cpu"] >= 0 and 1 <= row["asr"]["peak_reserved"] <= 4,
            "input or resource")
    chronology(previous, row["start"], *stages["load"][:2], *stages["begin"][:2], row["origin"],
               end, last[0], row["sealed"], last[1], last[5], row["finish_begin"],
               row["asr"]["drain_begin_ns"], row["asr"]["drained_ns"], *stages["finish"][:2],
               row["recognized"], row["cue_ready"], *stages["close"][:2],
               row["closed"], row["end"], row["settled"])
    require(last[3] <= row["asr"]["drained_ns"], "unfinished ASR")
    draft_trace(row)
    final_trace(row)


def replay(stage, plan, assignment, rows, report):
    order = schedule(rows, int(stage[-1]))
    require(report["order"] == [list(pair) for pair in order], "block order")
    journal = recover(OUTPUT / stage, stage, plan, assignment, order)
    turns = journal["rows"]
    require(len(turns) == 8 and not journal["pending"] and report["head"] == journal["head"]
            and report["released_leases"] == sum(r["leases"] for r in turns), "incomplete block")
    previous = report["prepared"]
    for turn in turns:
        validate(turn, rows[turn["slot"]], previous)
        previous = turn["settled"]
    chronology(previous, report["ended"])
    return turns


def detail(row):
    reply = row["reply"]
    end = end_of_input(row)
    items = row["updates"]
    extra = dict(
        seal_overrun=row["sealed"] - end, all_updates=len(items),
        eligible_updates=len(callbacks(row)),
        callback_after_E=sum(e["published"] > end for e in items),
        asr_setup=row["asr_setup"], asr_thread_cpu=row["asr"]["thread_cpu"],
        foreground_cpu=row["foreground_cpu"], capture_cpu=row["capture_cpu"],
        asr_drain=row["asr"]["drained_ns"] - row["asr"]["drain_begin_ns"],
        alignment=row["recognized"] - row["asr"]["drained_ns"],
        asr_tail=row["recognized"] - end, cue_tail=row["cue_ready"] - end, closed_tail=row["closed"] - end,
        held_mlx_delta=row["retained"], peak_reserved=row["asr"]["peak_reserved"],
        drafts_ended=Counter(s["status"] for s in row["draft"]["streams"]),
        changes=sum(o["changed"] for o in row["draft"]["observations"][1:]),
        superseded_streams=sum(r["superseded"] for r in row["draft"]["streams"]),
        voice_thread_cpu=sum(w["thread_cpu_ns"] for w in reply["work"]),
        discarded_voice=sum(w["wall_ns"] for w in reply["work"] if not w["released"]),
    )
    if reply["request"] is not None:
        extra.update(request=reply["request"] - end, reply_cpu=reply["cpu"], reply_wall=reply["wall"])
    return extra


def compare(turns, block):
    result = []
    for i in range(0, 8, 2):
        by_arm = {r["arm"]: r for r in turns[i:i + 2]}
        pair = score_pair(by_arm["stock"], by_arm["shadow"])
        pair.update(cold=i == 0, first_arm=turns[i]["arm"], block=block)
        for arm, row in by_arm.items():
            pair[arm].update(detail(row))
        result.append(pair)
    return result


def summarize(pairs):
    return dict(n=len(pairs), zero_prefix=sum(p["shadow"]["drafted"] == 0 for p in pairs),
                zero_match=sum(p["j"] == 0 for p in pairs), j=distribution([p["j"] for p in pairs]),
                eligible_improvements=sum(p["j"] > 0 and p["saved_ns"] > 0 for p in pairs),
                modeled_credit_only=distribution([p["shadow"]["actual"] - p["shadow"]["modeled"]
                                                   for p in pairs if p["accepted"]]),
                zero_eligible=sum(p["shadow"]["eligible_updates"] == 0 for p in pairs),
                declines=sum(not p["accepted"] for p in pairs), exact=sum(p["exact"] for p in pairs),
                paired={k: distribution([p[k] for p in pairs if p[k] is not None])
                        for k in ("saved_ns", "observed_ns", "serialized_ns", "serial_stock_ns")},
                arms={arm: {key: distribution([p[arm][key] for p in pairs if p[arm].get(key) is not None])
                            for key in ("actual", "last", "modeled", "cpu", "setup", "wall", "stall", "credit_D",
                                        "credit_S", "first", "decision", "issue", "complete", "feedback")}
                      for arm in ("stock", "shadow")},
                early={key: distribution([p["shadow"]["draft"][key] for p in pairs])
                       for key in pairs[0]["shadow"]["draft"]})


def pooled(turns):
    delays = {k: [] for k in ("listener", "foreground", "asr", "joint")}
    for row in turns:
        for i, packet in enumerate(row["packets"]):
            due = row["origin"] + min((i + 1) * TICK, row["samples"]) * NS // RATE
            listener, front, asr = packet[4], packet[5], packet[3]
            for name, t in zip(delays, (listener, front, asr, max(front, asr)), strict=True):
                delays[name].append(t - due)
    return {k: distribution(v) for k, v in delays.items()}


def interrupted(stage, assignment):
    require(stage in ("block1", "block2", "block3", "block4"), "block")
    root = OUTPUT / stage
    admission, guard = read(root / "admission.json"), read(root / "guard.json")
    previous, rows = preceding(stage, assignment)
    require(guard["status"] == "stopped" and guard.get("empty_group") and
            admission["previous"] == previous and admission["assignment"] == assignment
            and admission["stage"] == stage and admission["plan"] == guard["plan"], "interruption")
    order = schedule(rows, int(stage[-1]))
    progress = recover(root, stage, admission["plan"], assignment, order)
    turns = progress["rows"]
    return dict(incomplete=True, review=False, completed=len(turns), paired=len(turns) // 2,
                pending=progress["pending"], last_seal=progress["head"], peak=guard["combined"],
                status=Counter(r["identity"]["status"] for r in turns),
                drafts=sum(len(r["draft"]["streams"]) for r in turns))


def verify(rows, assignment):
    previous = None
    all_turns, pairs, setup = [], [], []
    for stage in ("synthetic", "inventory", "block1", "block2", "block3", "block4"):
        record, guard = read_stage(stage, previous, assignment if stage.startswith("block") else None)
        previous = digest(OUTPUT / stage / "guard.json")
        if stage == "inventory":
            exposure = record["data"]["counts"]
        if not stage.startswith("block"):
            continue
        report = record["data"]
        turns = replay(stage, record["plan"], assignment, rows, report)
        all_turns.extend(turns)
        pairs.extend(compare(turns, int(stage[-1])))
        first = turns[0]
        start = guard["grant_ns"]
        chronology(start, report["admitted"], report["prepared"], first["start"])
        releases = first["reply"]["releases"]
        setup.append(dict(preflight=guard["preflight_ns"], grant_to_prepared=report["prepared"] - start,
                          grant_to_capture=first["origin"] - start, grant_to_first=releases[0] - start if releases else None,
                          listener=report["listener_setup_ns"], language=report["decode"]["language_setup_ns"],
                          warm_voice=report["voice_warm_ns"], input_read=report["input_read_ns"],
                          wall=record["wall_ns"], cpu=record["cpu_ns"], setup_cpu=report["setup_cpu_ns"],
                          peak_combined=guard["combined"], peak_self=record["peak_self"],
                          peak_child=record["peak_child"]))
    groups = {k: [p for p in pairs if p["kind"] == k] for k in ("long", "brief")}
    groups.update(all=pairs, cold_pairs=[p for p in pairs if p["cold"]], warm_pairs=[p for p in pairs if not p["cold"]])
    groups.update({k + "_warm": [p for p in groups[k] if not p["cold"]] for k in ("long", "brief")})
    return dict(decision=evaluate(pairs), measured_speed_claim=False, playback=False, draft_verifier_run=False,
                setup=setup, exposure=exposure, comparisons=pairs,
                groups={k: summarize(v) for k, v in groups.items()},
                packet_delay={arm: pooled([r for r in all_turns if r["arm"] == arm]) for arm in ("stock", "shadow")})
