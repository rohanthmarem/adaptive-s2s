from scripts.decode_d51 import encode, require, sha
from scripts.decode_d51.score import compare, number, observation, read_ort, stats

from . import ARMS, select_mode


def direct(base, candidate, gate):
    result = compare(base, candidate, gate | {"pooled_miss_ratio_max": 1, "pooled_positive_excess_ratio_max": 1})
    del result["gates"]["paired"]
    result["gates"]["turn_cpu"] = result["candidate"]["cpu"] < result["control"]["cpu"]
    result["passed"] = all(result["gates"].values())
    return result


def contrasts(plan, groups):
    spec = plan["comparison"]
    target = groups[spec["candidate"]]
    pairs = {arm: compare(groups[arm], target, plan["gate"]) for arm in spec["required_d51_controls"]}
    staged = spec["attribution_control"]
    pairs[staged] = direct(groups[staged], target, plan["gate"])
    descriptive = {}
    for base, treatment in spec["descriptive_pairs"]:
        numbers = compare(groups[base], groups[treatment], plan["gate"])
        descriptive[treatment + "_vs_" + base] = {
            key: numbers[key] for key in ("control", "candidate", "delta_ns", "mismatches")
        }

    def interaction(measures, nested=False):
        delta = {k: [] for k in measures}
        for rows in zip(target, groups[staged], groups["parked"], groups["rebuilt"], strict=True):
            both, stage, parked, stock = [r["ns"] for r in rows] if nested else rows
            for key in measures:
                delta[key].append((both[key] - stage[key]) - (parked[key] - stock[key]))
        return delta

    return {
        "pairs": pairs, "descriptive": descriptive, "qualified": all(item["passed"] for item in pairs.values()),
        "interaction_ns": interaction(("turn_cpu", "owner_cpu", "foreground_cpu", "residual_cpu", "excess",
                                       "eof_recognition", "setup"), nested=True),
        "interaction_counts": interaction(("misses", "foreground_misses")),
    }


def summary(plan, workers, build):
    q = plan["qualification"]
    grouped = {arm: [] for arm in ARMS}
    expected_ort = read_ort(plan)
    require(build["stock"] != build["library"], "unrebuilt frontend")
    for idx, (worker, expected) in enumerate(zip(workers, q["workers"], strict=True)):
        arm, *ids = expected
        require(worker["index"] == idx and worker["arm"] == arm and worker["status"] == "complete"
                and worker["binary"] == {"library": build["stock" if arm == "wheel" else "library"], "ort": expected_ort}
                and worker["threads"] == 1, "worker provenance")
        require(all(number(worker[k]) and worker[k] > 0 for k in ("cpu_ns", "peak_bytes", "wall_ns", "import_ns"))
                and worker["wall_ns"] >= worker["import_ns"], "worker clocks")
        mode, _, expected_option = select_mode(arm)
        for trace, index in zip(worker["runs"], ids, strict=True):
            require(trace["variant"] == arm and type(trace["frontend"]) is int
                    and trace["frontend"] == expected_option, "frontend receipt")
            row = observation(trace, q["ordered"][index], mode)
            ns = row["ns"]
            ns["residual_cpu"] = ns["turn_cpu"] - ns["foreground_cpu"] - ns["owner_cpu"]
            require(ns["residual_cpu"] >= 0, "CPU attribution")
            grouped[arm].append(row | {"variant": arm, "frontend": expected_option})
    for arm, group in grouped.items():
        require([r["id"] for r in group] == [r["id"] for r in q["ordered"]] and
                sum(r["deadlines"] for r in group) == q["deadline_denominator_per_arm"], "missing exposure")
    for group in zip(*grouped.values(), strict=True):
        require(len({r["identity"]["pcm"] for r in group}) == 1 and
                group[0]["identity"]["pcm"] != plan["source"]["exclude_prior_float32_sha256"], "input mismatch")
    totals = {}
    for arm, rows in grouped.items():
        totals[arm] = {key: sum(r[key] for r in rows) for key in ("deadlines", "misses", "foreground_misses", "either_misses")}
        totals[arm]["ns"] = {key: stats([r["ns"][key] for r in rows]) for key in rows[0]["ns"]}
        values = [trace for w in workers if w["arm"] == arm for trace in w["runs"]]
        timings = {k: [] for k in ("arrival", "queue", "service", "completion", "foreground")}
        for trace in values:
            for (due, arrival, posted), (submit, start, end, _) in zip(trace["blocks"], trace["lane"]["calls"], strict=True):
                for key, value in zip(timings, (arrival - due, start - submit, end - start, end - due, posted - due), strict=True):
                    timings[key].append(value)
        totals[arm]["packet_ns"] = {k: stats(v) for k, v in timings.items()}
    return {"study": "D52", "exposed_inputs": len(q["ordered"]), "asr_only": True, "promotion": False,
            **contrasts(plan, grouped),
            "turns": grouped, "aggregate": totals, "exposure": plan["source"]["exposure"],
            "attribution": plan["source"]["attribution"], "license": plan["source"]["license_url"],
            "workers": [{k: v for k, v in worker.items() if k != "runs"} for worker in workers],
            "worker_sha256": [sha(encode(worker)) for worker in workers]}
