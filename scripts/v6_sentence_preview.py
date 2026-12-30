from __future__ import annotations

from collections import Counter
from copy import deepcopy
from statistics import median
from time import perf_counter_ns

from inkling_duplex.sentence_preview import GAP, MODES, OnsetSession


ROWS = (0, 36, 72)
ORDER = ("ABC", "CBA", "CAB", "ACB", "BCA", "BAC", "ABC", "CBA", "CAB", "ACB", "BCA", "BAC")
SCHEDULE = tuple(
    (ROWS[i // 4], i % 4, MODES["ABC".index(arm)])
    for i, order in enumerate(ORDER) for arm in order
)
LANGUAGE = ("prompt", "tokens", "generated", "terminal", "native_status", "status", "repeats", "text")
SOUND = ("segments", "pcm", "frames", "nonzero", "leading_zeros")


def _triples(rows):
    for i in range(0, len(rows), 3):
        yield i // 3, rows[i:i + 3]


def check_guard(guard):
    result = guard()
    if result is False:
        raise RuntimeError("D39 guard refused the operation")


def _duration(spans, start, end):
    total = 0
    for a, b in spans:
        if not start <= a <= b <= end:
            raise ValueError("Overlapping or invalid intervals on a serial worker")
        total += b - a
        start = b
    return total


def _validate(row):
    audio, work = row["audio"], row["work"]
    decision, total = row["decision_ns"], row["wall_ns"]
    steps, offer = row["steps_ns"], row["offer_after"]
    preview = [w for w in work if w["preview"]]
    if (
        not 0 <= decision <= total
        or row["status"] not in ("accepted", "blocked", "empty", "incomplete", "repeated_trigram", "changed_head")
        or (audio is not None) != (row["status"] == "accepted")
        or not 1 <= row["generated"] <= 192
        or len(steps) != row["generated"] or row["first_id_ns"] != steps[0][1]
        or row["decoder_step_ns"] != _duration(steps, 0, decision)
        or len(preview) != int(offer is not None)
        or preview and (
            row["mode"] != "preview" or not work[0]["preview"] or preview[0]["creates"] > 1
            or not 0 < offer < len(steps) or not steps[offer - 1][1] <= preview[0]["issued_ns"] <= steps[offer][0]
        )
        or row["terminal"] == "length" and row["generated"] != 192
        or row["repeats"] < 0
        or any((w["released"] != bool(audio)) or (not w["preview"] and not audio) for w in work)
    ):
        raise ValueError("Inconsistent trial disposition")
    previous = 0
    for w in work:
        issued, begin, end = w["issued_ns"], w["start_ns"], w["end_ns"]
        calls = w["calls_ns"]
        if (
            not previous <= issued <= total or len(calls) != w["creates"]
            or w["discard_ns"] is not None and not issued <= w["discard_ns"] <= total
            or not w["preview"] and issued < decision
        ):
            raise ValueError("Unexpected synthesis issue or discard")
        if begin is None:
            if (
                end is not None or w["released"] or w["discard_ns"] is None
                or any(w[k] for k in ("creates", "wall_ns", "decoder_overlap_ns", "create_ns", "thread_cpu_ns", "generated_frames"))
            ):
                raise ValueError("Invalid unstarted preview")
            continue
        overlap = sum(max(0, min(b, d) - max(a, c)) for a, b in steps for c, d in calls)
        if (
            not issued <= begin <= end <= total or w["wall_ns"] != end - begin
            or w["create_ns"] != _duration(calls, begin, end)
            or w["decoder_overlap_ns"] != overlap or not w["preview"] and overlap
            or w["released"] != (w["discard_ns"] is None)
        ):
            raise ValueError("Invalid serial synthesis trace")
        previous = end
    if not audio:
        return
    parts = audio["segments"]
    times = audio["release_ns"]
    if (
        not times or not parts or row["terminal"] != "stop" or row["native_status"] != "candidate"
        or not row["text"] or row["repeats"] or len(times) != len(work)
        or len(work) not in (1, len(parts)) or row["mode"] == "whole" and len(work) != 1
        or preview and (len(parts) < 2 or len(work) != len(parts))
        or audio["leading_zeros"] != parts[0]["leading_zeros"]
        or audio["projected_first_nonzero_ns"] != times[0] + audio["leading_zeros"] * 10**9 // 24000
        or times[0] != audio["first_nonzero_ready_ns"] or times != sorted(times)
        or not decision <= times[0] <= times[-1] <= total
        or any(w["end_ns"] > t for w, t in zip(work, times, strict=True))
        or any(w["issued_ns"] < t for w, t in zip(work[1:], times[:-1], strict=True))
        or sum(w["creates"] for w in work) != len(parts)
        or sum(w["generated_frames"] for w in work) != sum(p["frames"] for p in parts)
        or any(not 0 <= p["leading_zeros"] < p["frames"] for p in parts)
        or audio["frames"] != sum(p["frames"] for p in parts) + (len(parts) - 1) * GAP
        or not 0 < audio["nonzero"] <= audio["frames"] or audio["projected_stall_ns"] < 0
    ):
        raise ValueError("Invalid accepted PCM or readiness")


def audit(rows):
    if tuple((r["row"], r["code"], r["mode"]) for r in rows) != SCHEDULE:
        raise ValueError("Expected every P40 trial exactly once in order")
    for row in rows:
        _validate(row)
    matched = []
    failures = []
    for i, triple in _triples(rows):
        arms = {r["mode"]: r for r in triple}
        ref = arms["whole"]
        if any(r["prompt"] != ref["prompt"] for r in triple):
            raise ValueError("Changed prompt within triple")
        issues = [k for k in LANGUAGE if any(r[k] != ref[k] for r in triple)]
        if all(r["audio"] for r in triple):
            issues.extend(k for k in SOUND if any(r["audio"][k] != ref["audio"][k] for r in triple))
        if issues:
            failures.append({"index": i, "differences": issues})
        elif ref["audio"]:
            matched.append(i)
    if any(len({r["prompt"] for r in rows if r["row"] == index}) != 1 for index in ROWS):
        raise ValueError("Cue changed the prompt")
    previews = [r for r in rows if r["mode"] == "preview" and r["offer_after"]]
    return {
        "trials": len(rows), "triples": len(ORDER), "failures": failures, "matched_accepted": matched,
        "status": {m: dict(Counter(r["status"] for r in rows if r["mode"] == m)) for m in MODES},
        "proposed": len(previews),
        "discarded": dict(Counter(r["status"] for r in previews if r["status"] != "accepted")),
        "accepted_without_offer": sum(
            r["mode"] == "preview" and not r["offer_after"] and r["status"] == "accepted" for r in rows
        ),
    }


def _ms(values):
    ordered = sorted(n / 1e6 for n in values)
    if not ordered:
        return {"n": 0}
    return {
        "n": len(ordered), "p50": median(ordered), "p95": ordered[(95 * len(ordered) - 1) // 100],
        "max": ordered[-1], "total": sum(ordered),
    }


def _cost(rows):
    jobs = [w for r in rows for w in r["work"]]
    lost = [w for w in jobs if not w["released"]]
    return {
        "n": len(rows), "synthesize_calls": sum(w["start_ns"] is not None for w in jobs),
        "native_calls": sum(w["creates"] for w in jobs),
        "generated_frames": sum(w["generated_frames"] for w in jobs),
        "discarded_native_calls": sum(w["creates"] for w in lost),
        "discarded_frames": sum(w["generated_frames"] for w in lost),
        "discarded_tts_ms": sum(w["wall_ns"] for w in lost) / 1e6,
        "discarded_thread_cpu_ms": sum(w["thread_cpu_ns"] for w in lost) / 1e6,
        "tts_ms": sum(w["wall_ns"] for w in jobs) / 1e6,
        "tts_thread_cpu_ms": sum(w["thread_cpu_ns"] for w in jobs) / 1e6,
        "all_overlap_ms": sum(w["decoder_overlap_ns"] for w in jobs) / 1e6,
        "discarded_overlap_ms": sum(w["decoder_overlap_ns"] for w in lost) / 1e6,
        "wall_ms": _ms(r["wall_ns"] for r in rows),
        "decision_ms": _ms(r["decision_ns"] for r in rows),
        "process_cpu_ms": _ms(r["cpu_ns"] for r in rows),
        "decoder_step_ms": _ms(r["decoder_step_ns"] for r in rows),
    }


def _paired(groups):
    def onset(row):
        return row["audio"]["first_nonzero_ready_ns"]

    result = {}
    for a, b in (("whole", "split"), ("split", "preview"), ("whole", "preview")):
        diff = [onset(g[b]) - onset(g[a]) for g in groups]
        result[b + "_minus_" + a] = {
            "first_nonzero_ms": _ms(diff), "earlier": sum(x < 0 for x in diff),
            "wall_ms": _ms(g[b]["wall_ns"] - g[a]["wall_ns"] for g in groups),
            "decision_ms": _ms(g[b]["decision_ns"] - g[a]["decision_ns"] for g in groups),
            "process_cpu_ms": _ms(g[b]["cpu_ns"] - g[a]["cpu_ns"] for g in groups),
            "extra_stalls": sum(
                g[b]["audio"]["projected_stall_ns"] > g[a]["audio"]["projected_stall_ns"] for g in groups
            ),
        }
    for arm in MODES:
        result[arm] = {
            "first_nonzero_ms": _ms(onset(g[arm]) for g in groups),
            "projected_first_nonzero_ms": _ms(g[arm]["audio"]["projected_first_nonzero_ns"] for g in groups),
            "projected_stall_ms": _ms(g[arm]["audio"]["projected_stall_ns"] for g in groups),
            "overlap_ms": _ms(sum(w["decoder_overlap_ns"] for w in g[arm]["work"]) for g in groups),
        }
    return result


def _report(rows):
    receipt = audit(rows)
    matched = {
        i: {r["mode"]: r for r in triple}
        for i, triple in _triples(rows) if i in receipt["matched_accepted"]
    }
    overlapped = [
        g for g in matched.values()
        if any(w["decoder_overlap_ns"] > 0 for w in g["preview"]["work"])
    ]
    comparisons = None
    if not receipt["failures"] and matched:
        comparisons = {
            "all_accepted": _paired(list(matched.values())),
            "without_first_triple": _paired([g for i, g in matched.items() if i]),
            "overlap_observed": _paired(overlapped),
        }
    cost = {arm: _cost([r for r in rows if r["mode"] == arm]) for arm in MODES}
    delta = {
        k: cost["preview"][k] - cost["split"][k]
        for k in ("native_calls", "synthesize_calls", "generated_frames", "tts_ms", "tts_thread_cpu_ms")
    }
    delta.update({
        k: cost["preview"][k]["total"] - cost["split"][k]["total"]
        for k in ("process_cpu_ms", "wall_ms", "decision_ms")
    })
    return receipt | {
        "cost_all_attempts": cost, "preview_minus_split_all_totals": delta,
        "paired": comparisons, "matched_with_overlap": len(overlapped),
        "observed_playback": False, "promote": False,
    }


def collect(generator, vocab, voice, prompts, *, guard, emit):
    if tuple(prompts) != ROWS or not callable(guard) or not callable(emit):
        raise ValueError("Expected registered prompts, a guard and a receipt sink")
    rows = []
    with OnsetSession(generator, vocab, voice) as session:
        check_guard(guard)
        start = perf_counter_ns()
        session.warm()
        warm_ns = perf_counter_ns() - start
        for index, code, mode in SCHEDULE:
            check_guard(guard)
            begin = perf_counter_ns()
            try:
                result = session.measure(list(prompts[index]), code, mode)
            except Exception as exc:
                emit({
                    "row": index, "code": code, "mode": mode, "status": "error",
                    "error": type(exc).__name__, "wall_ns": perf_counter_ns() - begin,
                })
                raise
            row = {"row": index} | result
            emit(deepcopy(row))
            rows.append(row)
            _validate(row)
        check_guard(guard)
    return {"warm_ns": warm_ns, "rows": rows, "audit": audit(rows), "timing_evidence": False}
