from __future__ import annotations

from statistics import median

from . import NS, RATE, TICK, encoded, protocol, require
from .inventory import KINDS
from .shadow import ELIGIBLE, LIMIT


def distribution(values):
    x = sorted(values)
    return dict(n=len(x), sum=sum(x), p50=median(x) if x else None,
                p95=x[(95 * len(x) - 1) // 100] if x else None, max=x[-1] if x else None)


def prefix_length(early, actual):
    require(max(len(early), len(actual)) <= LIMIT, "prefix cap")
    same = [a == b for a, b in zip(early, actual)]
    require(same == sorted(same, reverse=True), "inconsistent prefix chain")
    return sum(same)


def ordered(spans):
    last = 0
    for start, end in spans:
        require(type(start) is type(end) is int and last <= start <= end, "invalid interval order")
        last = end


def deadlines(packets, origin, samples):
    due = [origin + n * NS // RATE for n in (*range(TICK, samples, TICK), samples)]
    require(len(packets) == len(due) and samples > 0, "packet count")
    ordered((p[0], p[5]) for p in packets)
    ordered((p[2], p[3]) for p in packets)
    result = {}
    completion = {"foreground": [], "asr": [], "joint": [], "listener": []}
    for at, row in zip(due, packets, strict=True):
        begin, enqueue, start, end, listen, front = row
        require(all(type(t) is int for t in row) and at <= begin <= enqueue <= listen <= front
                and enqueue <= start <= end, "packet clocks")
        completion["foreground"].append(front)
        completion["listener"].append(listen)
        completion["asr"].append(end)
        completion["joint"].append(max(front, end))
    for name, values in completion.items():
        excess = [max(0, done - nxt) for done, nxt in zip(values[:-1], due[1:], strict=True)]
        delays = [done - at for done, at in zip(values, due, strict=True)]
        result[name] = distribution(delays) | dict(
            count=len(excess), misses=sum(t > 0 for t in excess), excess=sum(excess),
            max_excess=max(excess, default=0), tail=delays[-1],
        )
    return result


def costs(work, winner, j, end_ns, asr, *, retired=None):
    ordered((r["start"], r["end"]) for r in work)
    ordered(asr)
    wall = pre = overlap = useful = superseded = unmatched = 0
    thread = useful_thread = 0
    overrun = max_overrun = overdue = late = steps = 0
    for row in work:
        a, b, due = row["start"], row["end"], row["deadline"]
        require(row["kind"] in ("step", "render", "close") and row["stream"] in ELIGIBLE
                and type(row["ordinal"]) is int and 0 <= row["ordinal"] <= LIMIT, "draft trace")
        wall += b - a
        thread += row.get("thread_cpu", 0)
        pre += max(0, min(b, end_ns) - a)
        overlap += sum(max(0, min(b, y) - max(a, x)) for x, y in asr)
        if due is not None:
            delta = max(0, b - max(a, due))
            overrun += delta
            max_overrun = max(max_overrun, delta)
            overdue += int(delta > 0)
        if row["kind"] == "step":
            steps += 1
            late += int(b > end_ns)
            superseded_step = row["stream"] != winner if retired is None else row["stream"] in retired
            if superseded_step:
                superseded += b - a
            elif row["stream"] == winner and 1 <= row["ordinal"] <= j and b <= end_ns:
                useful += b - a
                useful_thread += row.get("thread_cpu", 0)
            else:
                unmatched += b - a
    return dict(wall=wall, pre_E=pre, post_E=wall - pre, asr_overlap=overlap, non_overlap=wall - overlap,
                superseded=superseded, useful=useful, unmatched=unmatched, unused=wall - useful,
                overhead=wall - useful - superseded - unmatched, steps=steps, late=late,
                overrun=overrun, max_overrun=max_overrun, overdue=overdue,
                thread_cpu=thread, useful_thread_cpu=useful_thread, unused_thread_cpu=thread - useful_thread)


def stalls(releases, frames):
    cursor = releases[0]
    stall = 0
    for at, size in zip(releases, frames, strict=True):
        require(type(size) is int and size > 0, "empty chunk")
        stall += max(0, at - cursor)
        cursor = max(at, cursor) + size * NS // 24000
    return stall


def opportunity(reply, end_ns, j):
    steps = reply["steps"]
    ordered(steps)
    releases, frames = reply["releases"], reply["frames"]
    d, s, q = reply["decision"], reply["issue"], reply["complete"]
    require(0 < len(steps) <= 192 and type(j) is int and 0 <= j <= min(LIMIT, len(steps))
            and releases and releases == sorted(releases) and len(releases) == len(frames)
            and end_ns <= reply["request"] <= steps[0][0] and steps[-1][1] <= d
            and steps[0][1] <= s <= q and max(d, q) <= releases[0], "reply clocks")
    feedback = steps[1:j + 1]
    at_d, at_s = (sum(b - a for a, b in feedback if b <= cut) for cut in (d, s))
    r = releases[0]
    modeled = max(d - at_d, q - at_s) + (r - max(d, q))
    require(end_ns <= modeled <= r, "modeled clock")
    return dict(actual=r - end_ns, modeled=modeled - end_ns, last=releases[-1] - end_ns,
                first=steps[0][1] - end_ns, decision=d - end_ns, issue=s - end_ns, complete=q - end_ns,
                stall=stalls(releases, frames), first_only_stall=stalls([modeled, *releases[1:]], frames),
                overlap=max(0, min(d, q) - s), credit_D=at_d, credit_S=at_s,
                steps=len(steps), feedback=sum(b - a for a, b in steps[1:]))


def end_of_input(row):
    return row["origin"] + row["samples"] * NS // RATE


def arm_metrics(row, j):
    draft, reply = row["draft"], row["reply"]
    packets = row["packets"]
    end = end_of_input(row)
    require(row["start"] <= row["origin"] < end <= row["end"] and row["cpu"] > 0, "turn bounds")
    result = dict(cpu=row["cpu"], wall=row["end"] - row["start"], setup=row["origin"] - row["start"],
                  deadlines=deadlines(packets, row["origin"], row["samples"]),
                  draft=costs(draft["work"], draft["winner"], j, end, [(p[2], p[3]) for p in packets],
                              retired={s["stream"] for s in draft["streams"] if s["superseded"]}),
                  late_steps=draft["late_steps"], drafted=len(draft["prefix"]), streams=len(draft["streams"]),
                  skips=draft["skipped"], status=row["identity"]["status"])
    require(result["draft"]["late"] == result["late_steps"], "late count")
    if result["status"] == "accepted":
        result.update(opportunity(reply, end, j))
        require(row["identity"]["terminal"] == "stop" and reply["releases"][-1] <= row["end"]
                and len(reply["prefix"]) == min(LIMIT, len(reply["steps"]) - 1), "terminal")
    else:
        require(not reply["releases"] and not reply["frames"] and row["identity"]["pcm"] is None,
                "audio after refusal")
        result.update(actual=None, modeled=None, last=None, stall=0)
    return result


def validate_identity(identity):
    if identity["status"] == "accepted":
        require(type(identity["hard_code"]) is int and 0 <= identity["hard_code"] < 4
                and identity["terminal"] == "stop", "accepted route")
        for field in set(identity) - {"status", "hard_code", "terminal"}:
            value = identity[field]
            require(isinstance(value, str) and len(value) == 64
                    and all(ch in "0123456789abcdef" for ch in value), "missing final identity")


def score_pair(stock, shadow):
    require((stock["arm"], shadow["arm"]) == ("stock", "shadow") and stock["slot"] == shadow["slot"]
            and stock["samples"] == shadow["samples"] and not stock["draft"]["work"]
            and not stock["draft"]["prefix"], "pair")
    expected = set(protocol()["gates"]["exact"])
    require(set(stock["identity"]) == set(shadow["identity"]) == expected, "identity")
    for row in (stock, shadow):
        validate_identity(row["identity"])
    changed = sorted(k for k in expected if encoded(stock["identity"][k]) != encoded(shadow["identity"][k]))
    exact = not changed
    accepted = all(r["identity"]["status"] == "accepted" for r in (stock, shadow))
    require(not exact or stock["reply"]["prefix"] == shadow["reply"]["prefix"], "final chain mismatch")
    draft = shadow["draft"]
    available = [r["ordinal"] for r in draft["work"] if r["stream"] == draft["winner"] and
                 r["kind"] == "step" and r["ordinal"] and r["end"] <= end_of_input(shadow)]
    require(available == list(range(1, len(draft["prefix"]) + 1)) and
            bool(available) == (draft["winner"] is not None), "ineligible prefix")
    j = prefix_length(draft["prefix"], shadow["reply"]["prefix"]) if exact and accepted else 0
    a, b = arm_metrics(stock, 0), arm_metrics(shadow, j)
    eligible = accepted and exact
    return dict(slot=stock["slot"], kind=KINDS[stock["slot"] % 2], exact=exact, changed=changed,
                accepted=accepted, j=j, stock=a, shadow=b,
                observed_ns=a["actual"] - b["actual"] if accepted else None,
                saved_ns=a["actual"] - b["modeled"] if eligible else 0,
                serialized_ns=b["modeled"] + b["draft"]["pre_E"] if eligible else None,
                serial_stock_ns=a["actual"] + b["draft"]["wall"] if eligible else None)


LANES = ("foreground", "asr", "joint")


def lanes(pairs, arm):
    return {name: {field: sum(p[arm]["deadlines"][name][field] for p in pairs)
                   for field in ("count", "misses", "excess")} for name in LANES}


def evaluate(pairs):
    require(len(pairs) == 16 and sorted(p["slot"] for p in pairs) == list(range(16))
            and all(p["kind"] == KINDS[p["slot"] % 2] for p in pairs), "incomplete pairs")
    limits = protocol()["gates"]
    long = [p["saved_ns"] for p in pairs if p["kind"] == "long"]
    stock, shadow = (lanes(pairs, k) for k in ("stock", "shadow"))
    a, b = (sum(p[k]["cpu"] for p in pairs) for k in ("stock", "shadow"))
    top, base = limits["summed_turn_cpu_ratio_le"]
    gates = dict(
        exact=all(p["exact"] for p in pairs),
        median=median(long) > limits["long_median_gt_ns"],
        count=sum(x > 0 for x in long) >= limits["long_improve_ge"],
        worst=min(p["saved_ns"] for p in pairs) >= -limits["worst_modeled_regression_le_ns"],
        stalls=all(p["shadow"]["stall"] <= p["stock"]["stall"] for p in pairs),
        deadlines=all(shadow[lane][k] <= stock[lane][k] for lane in LANES for k in ("misses", "excess")),
        cpu=b * base <= a * top,
    )
    return dict(review=all(gates.values()), gates=gates, turns=32, pairs=16,
                long_improvements=sum(x > 0 for x in long), long_median_ns=median(long),
                worst_ns=min(p["saved_ns"] for p in pairs), disagreements=sum(not p["exact"] for p in pairs),
                declines=sum(not p["accepted"] for p in pairs), no_credit=sum(not p["j"] for p in pairs),
                cpu_ratio=b / a, stock_deadlines=stock, shadow_deadlines=shadow)
