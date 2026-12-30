from __future__ import annotations

from fractions import Fraction
from math import floor
from statistics import median

from scripts.decode_d56.clocks import graph_cost
from scripts.decode_d58 import score as original
from scripts.decode_d58.score import ARMS, OFFER, PAIRS, STEPS, assess, measured, numbers
from scripts.reasoning_audio_repair.common import encoded, require


STRICT = 1_200_000_000
ABSOLUTE = 1_489_400_000
PAIRED = 200_000_000
MAX_PAIRS = STEPS // 2


def optimize(scalars, prices):
    require(len(scalars) == len(prices) + 1
            and all(type(x) in (int, Fraction) and x > 0 for x in (*scalars, *prices)), "oracle costs")
    best = [(0, 0, ()), (scalars[0], 0, ())]
    for i, price in enumerate(prices, 1):
        cost, count, starts = best[-1]
        single = cost + scalars[i], count, starts
        cost, count, starts = best[-2]
        pair = cost + price, count + 1, (*starts, i)
        best.append(min(single, pair))
    cost, _, starts = best[-1]
    return dict(gain_ns=floor(sum(scalars) - cost), starts=list(starts))


def limits(budget, ready, stock):
    numbers((budget, ready, stock), 1)
    need = dict(strict=max(0, ready - STRICT + 1), absolute=max(0, ready - ABSOLUTE),
                paired=max(0, ready - stock + PAIRED))
    ratio = {key: float(2 - Fraction(STEPS * target, MAX_PAIRS * budget)) for key, target in need.items()}
    unit = budget * MAX_PAIRS // STEPS
    return dict(budget_ns=budget, need_ns=need, max_ratio=ratio, unit_gain_ns=unit, unit_ready_ns=ready - unit,
                unit_under_target=ready - unit < STRICT)


def timeline(row, evidence):
    ns, graph = row["ns"], evidence["voice"]["graph"]
    require(row["index"] == evidence["index"] and row["variant"] == evidence["variant"]
            and row["offer_after"] == OFFER, "trace assignment")
    steps = graph["steps_ns"]
    offer = ns["first_issued"]
    original_graph = graph_cost(graph["marks_ns"], steps, offer)
    require(encoded(original_graph) == encoded(graph) and ns["head_eval"] == sum(graph["eval_ns"][:OFFER])
            and ns["request_to_first_id"] == steps[0][1], "feedback trace")
    ready, decision, pcm = (ns["request_to_" + field] for field in ("ready", "decision", "private_pcm"))
    require(steps[-1][-1] <= decision and offer <= pcm and max(decision, pcm) <= ready <= ns["end_to_ready"]
            and ns["end_to_decision"] == ns["end_to_ready"] - ready + decision, "release origin")
    spans = [steps[i][1] - steps[i - 1][1] for i in range(1, OFFER)]
    spans[-1] += offer - steps[STEPS][1]
    budget = ns["head_eval"] - ns["request_to_first_id"]
    require(0 < budget <= sum(spans) == offer - steps[0][1], "feedback range")
    return budget, spans


def project(native, candidate, ns):
    row = original.project(native, candidate, ns)
    observed = native["decision_ns"] - candidate["decision_ns"]
    decision = min(row["decision_credit_ns"], observed)
    approval, pcm = ns["request_to_decision"], ns["request_to_private_pcm"]
    shift = max(approval - decision, pcm - row["head_credit_ns"]) - max(approval, pcm)
    require(shift >= row["release_shift_ns"], "optimistic release")
    return row | dict(observed_decision_difference_ns=observed, decision_credit_ns=decision, release_shift_ns=shift,
                      ready_ns=ns["end_to_ready"] + shift, last_release_ns=ns["end_to_last_release"] + shift)


def case(row, trace, control, block, measurement):
    budget, spans = timeline(row, trace)
    ns, stock = row["ns"], control["ns"]
    ready = ns["end_to_ready"]
    elapsed = sum(spans)
    native, prices = measurement
    numbers((native, *prices), 1)
    require(len(prices) == STEPS - 1, "oracle extent")
    bound = optimize([Fraction(budget, STEPS)] * STEPS, [Fraction(budget * v, native) for v in prices])
    relaxed = optimize(spans, [min(v, Fraction(elapsed * v, native)) for v in prices])
    for item in (bound, relaxed):
        item.update(ready_ns=ready - item["gain_ns"])
    candidates = {arm: project(block["native"], block[arm], ns) for arm in ARMS[1:]}
    return dict(index=row["index"], variant=row["variant"], stock_index=control["index"],
                ready_ns=ready, last_release_ns=ns["end_to_last_release"], stock_ready_ns=stock["end_to_ready"],
                stock_last_release_ns=stock["end_to_last_release"], stock_request_cpu_ns=stock["request_cpu"],
                stock_turn_cpu_ns=stock["turn_cpu"], evaluation=limits(budget, ready, stock["end_to_ready"]),
                elapsed=limits(elapsed, ready, stock["end_to_ready"]), oracle=bound, relaxed=relaxed,
                oracle_native_feedback_ns=native, oracle_verify_ns=prices,
                oracle_mean_ratio=float(Fraction(STEPS * sum(prices), native * len(prices))),
                native=measured(block["native"]), **candidates)


def describe(cases, values):
    gains = [c["ready_ns"] - t for c, t in zip(cases, values, strict=True)]
    deltas = [t - c["stock_ready_ns"] for c, t in zip(cases, values, strict=True)]
    return dict(n=len(values), under_target=sum(t < STRICT for t in values), earlier=sum(g > 0 for g in gains),
                median_gain_ns=median(gains), worst_gain_ns=min(gains), median_ns=median(values), worst_ns=max(values),
                paired_median_ns=median(deltas), worst_delta_ns=max(deltas))


def screen(cases, arm):
    rows = [c[arm] for c in cases]
    stats = describe(cases, [r["ready_ns"] for r in rows])
    stats.update(extra_cpu_ns=sum(r["additional_cpu_ns"] for r in rows),
                 worst_last_delta_ns=max(c[arm]["last_release_ns"] - c["stock_last_release_ns"] for c in cases),
                 worst_stall_ns=max(r["projected_stall_ns"] for r in rows))
    gates = dict(paired=stats["paired_median_ns"] <= -PAIRED, absolute=stats["median_ns"] <= ABSOLUTE,
                 all_earlier=stats["worst_delta_ns"] < 0, last_release=stats["worst_last_delta_ns"] <= 80_000_000,
                 stall=stats["worst_stall_ns"] == 0)
    for label, percent in (("request", 125), ("turn", 110)):
        key = label + "_cpu_ns"
        candidate = sum(r[key] for r in rows)
        control = sum(c["stock_" + key] for c in cases)
        require(control > 0, "control CPU")
        gates[label + "_cpu"] = 100 * candidate <= percent * control
        stats[label + "_cpu_delta_ns"] = candidate - control
        stats[label + "_cpu_headroom_ns"] = percent * control // 100 - candidate
    return stats | dict(gates=gates, passed=all(gates.values()), failed=sorted(k for k, v in gates.items() if not v))


def summarize(cases):
    return dict(cases=cases, clip=screen(cases, "clip"), full=screen(cases, "full"),
                baseline=describe(cases, [c["ready_ns"] for c in cases]),
                oracle=describe(cases, [c["oracle"]["ready_ns"] for c in cases]),
                relaxed=describe(cases, [c["relaxed"]["ready_ns"] for c in cases]),
                unit_evaluation=describe(cases, [c["evaluation"]["unit_ready_ns"] for c in cases]),
                unit_elapsed=describe(cases, [c["elapsed"]["unit_ready_ns"] for c in cases]))


def analyze(frozen, experiment, controls):
    first, warm = experiment["first"], experiment["warm"]
    cold, reference = frozen["summary"]["first"], frozen["summary"]["warm"]
    traces = frozen["evidence"]
    require(len(traces) == 9 and len(controls) == 5 and cold["index"] == 0 and cold["variant"] == "control"
            and [r["arm"] for r in first] == list(ARMS)
            and len({r["identity_sha256"] for r in first + warm}) == 1, "incomplete evidence")
    inherited = assess(warm, reference)
    blocks = [{r["arm"]: r for r in block} for block in [first, *(warm[i:i + 3] for i in range(0, len(warm), 3))]]
    separate = case(cold, traces[0], cold, blocks[0], controls[0])
    groups = {"control": [], "tiles": []}
    for (i, j), block, probe in zip(PAIRS, blocks[1:], controls[1:], strict=True):
        stock = reference[i - 1]
        for index in (i, j):
            row = reference[index - 1]
            groups[row["variant"]].append(case(row, traces[index], stock, block, probe))
    warm = {name: summarize(cases) for name, cases in groups.items()}
    primary = warm["tiles"]["clip"]
    passed = primary["passed"] and inherited["passed"]
    decision = "negative"
    if passed:
        decision = "strict_projection_only" if primary["under_target"] == 4 else "intermediate_only"
    return dict(first=separate, warm=warm, decision=decision, passed=passed, authorized=False,
                original_passed=inherited["passed"], original_failed=inherited["failed"],
                primary="clip", comparator="full", measured_candidate_audio=False, strict_below_ns=STRICT)
