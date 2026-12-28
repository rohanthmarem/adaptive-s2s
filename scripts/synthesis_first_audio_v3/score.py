from __future__ import annotations

import json
import math
from statistics import mean, median

from .clocks import compare
from .protocol import CASES, PLAN, ROOT, SPEC, jobs, pairs


def coverage():
    from scripts.synthesis_fast.study import DEVELOPMENT
    from scripts.synthesis_margin.cases import DEV

    from .publication import eligible, parts

    bundle = json.loads((ROOT / "scripts/synthesis_fourier_bundle/validation.json").read_bytes())["input"]
    panels = {
        "fast_dev": [t.phrases for group in DEVELOPMENT for t in group],
        "margin_dev": [t.phrases for group in DEV for t in group],
        "bundle_synthetic": [t[2] for group in bundle for t in group],
    }
    rows = {}
    for source, turns in panels.items():
        rows[source] = dict(
            turns=len(turns),
            multi_phrase=sum(len(t) > 1 for t in turns),
            two_calls_in_first_phrase=sum(len(parts(t[0])) == 2 for t in turns),
            text_eligible_if_direct=sum(eligible(t[0], "confirmed_direct") for t in turns),
        )
    return dict(synthetic=rows, public_text_only={k: sum(s[k] for s in rows.values()) for k in rows["fast_dev"]},
                real_traffic_fraction=None, actual_routes=None, actual_runway=None, population_saving_ms=None)


def stats(values):
    data = sorted(values)
    if not data:
        return None
    return dict(mean=mean(data), median=median(data), p95=data[math.ceil(0.95 * len(data)) - 1], n=len(data))


def compare_metric(left, right):
    return dict(A=stats(left), B=stats(right), A_minus_B=stats([a - b for a, b in zip(left, right, strict=True)]),
                B_over_A=mean(right) / mean(left) if mean(left) else None,
                B_faster=sum(b < a for a, b in zip(left, right, strict=True)))


def paired(a, b):
    if a["case"] != b["case"] or a["pair"] != b["pair"] or a["trim"] != b["trim"]:
        raise ValueError("Unpaired trial")
    match = a["audio"] == b["audio"]
    exact = match and all(a["audio"][k] for k in ("same_history", "same_pcm", "same_prefix", "same_pause"))
    if a["early"]:
        raise ValueError("Unexpected early baseline")
    if b["early"] and not b["timing"]["publish_ms"] < b["timing"]["both_calls_ms"]:
        raise ValueError("Prefix was not published before suffix completion")
    return dict(case=a["case"], pair=a["pair"], trim=a["trim"], exact=exact, early=b["early"],
                control=CASES[a["case"]][0] != "two", A=a["timing"], B=b["timing"], clocks=compare(a, b))


def assemble(blocks):
    groups = {}
    cold, warm = [], []
    for block, job in zip(blocks, jobs(), strict=True):
        if block["job"] != job or block["backend"] != "fourier":
            raise ValueError("Invalid block")
        index = job["case"]
        rows = [block["cold"], *block["warm"]]
        design = [dict(pair=-1, arm=job["cold"], trim=False)]
        if job["warm"]:
            design.extend(pairs())
        for row, identity in zip(rows, design, strict=True):
            if row["case"] != index or any(row[k] != v for k, v in identity.items()):
                raise ValueError("Reservation mismatch")
            groups.setdefault((index, row["pair"]), {})[row["arm"]] = row
    for (_, pair), arms in groups.items():
        (cold if pair < 0 else warm).append(paired(arms["A"], arms["B"]))
    if len(cold) != len(CASES) or len(warm) != SPEC["warm_pairs"]:
        raise ValueError("Missing trials")
    return cold, warm


def describe(rows):
    fields = [k for k in rows[0]["A"] if k != "packets_ms"]
    metrics = {k: compare_metric(*[[row[arm][k] for row in rows] for arm in "AB"]) for k in fields}
    clocks = {}
    for name in ("before_first", "between", "after_second"):
        entries = [r["clocks"][name] for r in rows if name in r["clocks"]]
        targets = [r["target_shift_ms"] for r in entries if r.get("target_shift_ms") is not None]
        clocks[name] = dict(
            paired=len(entries), missing=len(rows) - len(entries),
            target_shift_ms=stats(targets) if len(targets) == len(entries) else None,
            audible_ms=compare_metric(*[[r[arm + "_audible_ms"] for r in entries] for arm in "AB"]) if entries else None,
            finished_ms=compare_metric(*[[r[arm + "_finished_ms"] for r in entries] for arm in "AB"]) if entries else None,
            min_runway_ms=min((r["min_runway_ms"] for r in entries if r["min_runway_ms"] is not None), default=None),
            max_stall_samples=max((r["max_stall_samples"] for r in entries), default=None),
            max_abs_schedule_shift_ms=max((r["max_abs_schedule_shift_ms"] for r in entries), default=None),
        )
    return dict(n=len(rows), early=sum(row["early"] for row in rows),
                exact=sum(row["exact"] for row in rows), metrics=metrics, clocks=clocks)


def panel(rows):
    return {name: describe(group) for name, group in (
        ("all", rows), ("two", [r for r in rows if not r["control"]]), ("controls", [r for r in rows if r["control"]]),
    )}


def score(blocks, faults):
    cold, warm = assemble(blocks)
    arms = dict(warm=panel(warm), cold=panel(cold))
    cuts = faults["cuts"]
    interruptions = {
        arm: dict(n=len(rows), overcredit=sum(r["overcredit"] > 0 for r in rows.values()),
                  undercredit=sum(r["undercredit"] > 0 for r in rows.values()),
                  stale=sum(r["stale_samples"] for r in rows.values()))
        for arm, rows in cuts.items()
    }
    checks = PLAN["checks"]
    primary = arms["warm"]["two"]["clocks"]["before_first"]["target_shift_ms"]
    suffix = list(faults["suffix"].values())
    warm_calls = sum(len(r["audio"]["calls"]) for b in blocks for r in b["warm"])
    gates = dict(
        exact=all(r["exact"] for r in cold + warm),
        inputs=warm_calls == SPEC["normal_model_calls_max"],
        no_normal_stall=all(t["max_stall_samples"] == 0 for row in cold + warm for t in row["clocks"].values()),
        no_control_shift=all(
            t["max_abs_schedule_shift_ms"] == 0 for row in cold + warm if row["control"]
            for t in row["clocks"].values()
        ),
        no_stale=all(not r["stale_samples"] and r["same_samples"] for rows in cuts.values() for r in rows.values()),
        no_word_overcredit=interruptions["B"]["overcredit"] == 0,
        suffix_fault_detected=all(s["detected"] and not (s["retained_packets"] or s["replayed"] or s["stale_samples"])
                                  for s in suffix),
        delayed_fault_detected=faults["late"]["after"]["stall_samples"] > 0,
        duck_gain=faults["duck"],
        cpu=arms["warm"]["all"]["metrics"]["cpu_ms"]["B_over_A"] <= checks["mean_full_cpu_ratio_max"],
        target=bool(primary and primary["mean"] >= checks["normal_two_mean_target_shift_ms_min"]),
    )
    cases = []
    for i in range(len(CASES)):
        group = [r for r in warm if r["case"] == i]
        detail = describe(group)
        signatures = {
            (row["audio"]["untrimmed"], *(s["input"] for s in row["audio"]["calls"]))
            for block in blocks if block["job"]["case"] == i for row in [block["cold"], *block["warm"]]
        }
        cases.append(dict(case=i, early=detail["early"], exact=detail["exact"],
                          target_shift_ms=detail["clocks"]["before_first"]["target_shift_ms"],
                          mean_cpu_ratio=detail["metrics"]["cpu_ms"]["B_over_A"],
                          min_runway_ms=detail["clocks"]["before_first"]["min_runway_ms"],
                          warm_pairs=detail["n"], distinct_untrimmed_inputs_and_outputs=len(signatures)))
    return dict(
        panels=arms, fixtures=cases, gates=gates, passed=all(gates.values()), promotion=False,
        interruptions=interruptions, faults=faults, warm_model_calls=warm_calls,
        boundary_crossings=sum(r["audio"]["crossings"] for b in blocks for r in [b["cold"], *b["warm"]]),
        measurements=dict(anchor="authorized_text_submit", cold_anchor="process_launch", rms_db=-45, rms_frame_ms=10,
                          speech_endpoint_to_authorization_ms=None, acoustic_listener_ms=None, lexical_onset_ms=None,
                          hardware_latency_ms=None, absolute_user_end_to_audible_ms=None,
                          relative_content_shift="virtual_equal_pcm_no_stall", strata=list(arms),
                          cpu="process_through_finish_excludes_posthoc_audit", cancellation="synthetic_only"),
    )
