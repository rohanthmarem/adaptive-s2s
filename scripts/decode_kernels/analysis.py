from __future__ import annotations

import math
import statistics

ARMS = ("stock", "packed", "blas", "candidate")
PHASES = ("decoder", "encoder", "cross")
CONTROLS = ("stock", "packed")
CLOCKS = ("wall", "cpu", "thread")


def valid(ok, reason):
    if not ok:
        raise ValueError(reason)


def summary(values):
    times = sorted(values)
    valid(len(times) == 64 and min(times) >= 0 and 0 < sum(times) < 720 * 10**9, "sample_bounds")
    return {
        "total": sum(times),
        "mean": statistics.mean(times),
        "p50": statistics.median(times),
        "p95": times[math.ceil(0.95 * len(times)) - 1],
        "max": times[-1],
    }


def arm_summary(fields):
    values = list(map(int, fields))
    valid(len(values) == 3 * 66 and min(values) >= 0, "sample_count")
    stats = {name: summary(values[6 + i::3]) for i, name in enumerate(CLOCKS)}
    valid(stats["wall"]["p50"] and stats["cpu"]["p50"], "clock_resolution")
    return {
        "setup_ns": dict(zip(CLOCKS, values[:3], strict=True)),
        "first_ns": dict(zip(CLOCKS, values[3:6], strict=True)),
        "warm_ns": stats,
    }


def parse(output, shapes, report):
    records = []
    boundaries = [(i, j) for i in range(7) for j in range(10)]
    expected = [(p, i) for p in range(2) for i in (range(len(shapes)) if p == 0 else reversed(range(len(shapes))))]
    checked = []
    edges = []
    report["records"] = records
    complete = False
    for line in output.splitlines():
        tag, *fields = line.split()
        valid(not complete, "trailing_output")
        if tag == "cpu":
            report["features"] = dict(zip(("sme", "sme2", "dotprod"), map(int, fields), strict=True))
        elif tag == "probe":
            valid(fields == ["64", "1024"], "umopa_probe")
            report["sme"] = {"streaming_bytes": 64, "exact_cells": 1024}
        elif tag == "ort":
            valid(fields[0] == "1.23.2", "ort_version")
            report["ort"] = fields[0]
            report["runtime_setup_ns"] = dict(zip(CLOCKS, map(int, fields[1:]), strict=True))
        elif tag == "boundary":
            edges.append(tuple(map(int, fields)))
            report["cursor"] = ["boundary", *edges[-1]]
        elif tag == "boundaries":
            valid(edges == boundaries and fields == ["140", "225480", "4013520"], "boundary_schedule")
            report["edge_inputs"] = dict(zip(("cases", "dots", "bytes"), map(int, fields), strict=True))
        elif tag == "validate":
            checked.append(int(fields[0]))
            report["cursor"] = ["validate", checked[-1]]
        elif tag == "validated":
            valid(checked == list(range(len(shapes))) and fields == [str(len(shapes))], "shape_validation")
            report["fixtures"] = {
                "pairs": len(shapes),
                "dots": sum(s["m"] * s["n"] * 2 for s in shapes),
                "bytes": sum(s["m"] * s["k"] * 2 for s in shapes),
            }
        elif tag == "start":
            cursor = tuple(map(int, fields))
            valid(cursor == expected[len(records)], "pass_order")
            report["cursor"] = ["time", *cursor]
        elif tag == "activity":
            p, idx, cpu, thread, threads, running, packed, expanded = map(int, fields)
            valid((p, idx) == cursor and (p, idx) == expected[len(records)], "activity_order")
            valid(0 < cpu <= thread * 1.02 + 100000 and thread > 0 and threads >= 1 and 0 <= running <= 1,
                  "cpu_budget")
            s = shapes[idx]
            valid(packed == (s["k"] + 12) * s["n"] and expanded == (4 * s["k"] + 16) * s["n"],
                  "packing_footprint")
            records.append({
                "mirror": p, "id": idx, "activity_cpu_ns": cpu, "activity_thread_ns": thread,
                "threads_peak": threads, "running_peak": running,
                "packed_bytes": packed, "expanded_bytes": expanded, "arms": {},
            })
        elif tag == "arm":
            p, idx, arm, *numbers = fields
            valid((int(p), int(idx)) == (records[-1]["mirror"], records[-1]["id"]), "arm_order")
            arms = records[-1]["arms"]
            valid(arm in ARMS and arm not in arms, "duplicate_arm")
            arms[arm] = arm_summary(numbers)
        elif tag == "completed":
            complete = True
        else:
            raise ValueError("unknown_event")
    valid(complete and len(records) == len(expected) and all(tuple(r["arms"]) == ARMS for r in records),
          "incomplete_series")
    valid(set(report) >= {"features", "sme", "ort", "edge_inputs", "fixtures"}, "missing_checks")
    valid(report["features"]["sme"] == report["features"]["dotprod"] == 1, "unsupported_cpu")
    report.pop("cursor")
    report["timed_samples"] = len(records) * len(ARMS) * 64
    report["timed_calls"] = sum(32 if shapes[row["id"]]["group"] == "floor" else 1 for row in records) * 4 * 64
    report["shape_calls"] = sum(shapes[row["id"]]["group"] != "floor" for row in records) * 4 * 64
    report["max_threads"] = max(r["threads_peak"] for r in records)
    report["max_running"] = max(r["running_peak"] for r in records)
    report["process_to_thread"] = (
        sum(r["activity_cpu_ns"] for r in records) / sum(r["activity_thread_ns"] for r in records)
    )
    return records


def ratio(rows, overhead, control, clock, statistic, arm="candidate"):
    base = measured = charged = 0
    for shape, row in rows:
        count = shape["count"]
        base += count * row[control]["warm_ns"][clock][statistic]
        measured += count * row[arm]["warm_ns"][clock][statistic]
        charged += count * overhead[shape["dq"]][control]["warm_ns"][clock]["mean"]
    valid(base > 0, "invalid_reference_clock")
    return measured / base, (measured + charged) / base


def workspace(shape):
    m, k, n = shape["m"], shape["k"], shape["n"]
    padded_m = 16 * math.ceil(m / 16)
    return padded_m * (k + 4 * n) + 8 * m * n + int(shape["dq"]) * m * k


def sampled_costs(shapes, records):
    result = {}
    for name in ARMS:
        trials = [r["arms"][name] for r in records if shapes[r["id"]]["group"] != "floor"]
        result[name] = {
            "sessions": len(trials),
            "calls": len(trials) * 64,
            "setup_cpu_ms": sum(r["setup_ns"]["cpu"] for r in trials) / 1e6,
            "setup_wall_ms": sum(r["setup_ns"]["wall"] for r in trials) / 1e6,
            "first_wall_ms": sum(r["first_ns"]["wall"] for r in trials) / 1e6,
            "warm_cpu_ms": sum(r["warm_ns"]["cpu"]["total"] for r in trials) / 1e6,
            "warm_wall_ms": sum(r["warm_ns"]["wall"]["total"] for r in trials) / 1e6,
            "slowest_call_ms": max(r["warm_ns"]["wall"]["max"] for r in trials) / 1e6,
        }
    return result


def compare(shapes, records, spec):
    checks, tables = {}, []
    packing = {}
    for mirror in range(2):
        by_id = {r["id"]: r for r in records if r["mirror"] == mirror}
        valid(len(by_id) == len(shapes), "missing_shape")
        pairs = [(s, by_id[i]["arms"]) for i, s in enumerate(shapes)]
        overhead = {s["dq"]: row for s, row in pairs if s["group"] == "floor"}
        valid(set(overhead) == {True, False}, "missing_dispatch_floor")
        for control in CONTROLS:
            phases = {}
            for phase in (*PHASES, "single"):
                subset = [(s, r) for s, r in pairs if s["group"] == phase or (
                    phase == "single" and s["group"] == "decoder" and s["m"] == 1
                )]
                raw, adjusted = ratio(subset, overhead, control, "cpu", "mean")
                wall, adjusted_wall = ratio(subset, overhead, control, "wall", "p95")
                blas, adjusted_blas = ratio(subset, overhead, control, "cpu", "mean", "blas")
                by_m = {}
                for m in sorted({shape["m"] for shape, _ in subset}):
                    fixed = [(shape, row) for shape, row in subset if shape["m"] == m]
                    by_m[m] = ratio(fixed, overhead, control, "cpu", "mean")[1]
                phases[phase] = {
                    "cpu_ratio": raw, "charged_cpu_ratio": adjusted, "weighted_p95_ratio": wall,
                    "charged_weighted_p95_ratio": adjusted_wall, "blas_cpu_ratio": blas,
                    "charged_blas_cpu_ratio": adjusted_blas,
                    "charged_cpu_ratio_by_m": by_m, "worst_row_ratio": max(by_m.values()),
                    "best_row_ratio": min(by_m.values()),
                    "p95_regressions": sum(
                        r["candidate"]["warm_ns"]["wall"]["p95"] > r[control]["warm_ns"]["wall"]["p95"]
                        for _, r in subset
                    ),
                    "cpu_regressions": sum(
                        r["candidate"]["warm_ns"]["cpu"]["mean"] > r[control]["warm_ns"]["cpu"]["mean"]
                        for _, r in subset
                    ),
                }

            def hypothetical(key):
                return [
                    sum(prior[p] * (1 - phases[p][key]) for p in PHASES) / prior["worker"]
                    for prior in spec["prior_cpu_s"]
                ]

            headroom = hypothetical("charged_cpu_ratio")
            key = f"{control}_{mirror}"
            checks[key + "_cpu"] = min(headroom) >= spec["required_cpu_fraction"]
            checks[key + "_scope"] = all(p["charged_cpu_ratio"] <= 1 for p in phases.values())
            checks[key + "_tail"] = all(p["weighted_p95_ratio"] <= 1 for p in phases.values())
            tables.append({
                "mirror": mirror, "control": control, "phases": phases,
                "optimistic_cpu_saving": hypothetical("cpu_ratio"),
                "charged_cpu_saving": headroom,
                "worst_fixed_rows_saving": hypothetical("worst_row_ratio"),
                "best_fixed_rows_saving": hypothetical("best_row_ratio"),
                "charged_blas_cpu_saving": hypothetical("charged_blas_cpu_ratio"),
            })
        if mirror == 0:
            reps = {s["registry_ix"]: (s, by_id[i]) for i, s in enumerate(shapes) if s["group"] != "floor"}
            valid(len(reps) == 10, "matrix_inventory")
            for field in ("packed_bytes", "expanded_bytes"):
                packing[field] = sum(s["count"] * row[field] for s, row in reps.values())
            packing["u8_bytes"] = sum(s["count"] * s["k"] * s["n"] for s, _ in reps.values())
            packing["single_workspace_bytes"] = max(workspace(s) for s, _ in reps.values())
            packing["dedicated_workspace_bytes"] = sum(s["count"] * workspace(s) for s, _ in reps.values())
            valid(packing["u8_bytes"] == 218.625 * 2**20, "unexpected_inventory")
    packing["prior_peak_plus_panels_mib"] = spec["prior_peak_mib"] + packing["packed_bytes"] / 2**20
    for strategy in ("single", "dedicated"):
        packing[strategy + "_total_mib"] = (
            packing["prior_peak_plus_panels_mib"] + packing[strategy + "_workspace_bytes"] / 2**20
        )
    checks["estimated_panel_room"] = packing["single_total_mib"] < spec["guard"]["combined_mib"]
    return {
        "unweighted_shape_costs": sampled_costs(shapes, records),
        "checks": checks, "tables": tables, "storage": packing, "eligible": all(checks.values()),
        "failed": [key for key, passed in checks.items() if not passed],
    }
