from scripts.decode_d51 import encode, require, sha
from scripts.decode_d51.score import compare, number, observation, read_ort, stats
from scripts.decode_d52.score import direct

from . import mode
from .evidence import line_clocks, replay


GROUPS = ("eligible", "anterior", "other")
CLOCKS = ("queue", "service", "completion", "arrival", "foreground")
COUNTS = ("misses", "foreground_misses", "either_misses", "excess_ns")


def packet_records(trace, design):
    subset = design["clocks"]["partition"]
    blocks = trace["blocks"]
    packets = []
    for i, (block, call) in enumerate(zip(blocks, trace["lane"]["calls"], strict=True)):
        due, arrival, posted = block
        submitted, begin, end, _ = call
        entry = dict(queue=begin - submitted, service=end - begin, completion=end - due, arrival=arrival - due,
                     foreground=posted - due)
        if i + 1 < len(blocks):
            target = blocks[i + 1][0]
            group = next((g for g in GROUPS[:2] if i + 1 in subset[g]), "other")
            entry.update(group=group, misses=int(end > target), foreground_misses=int(posted > target),
                         either_misses=int(max(end, posted) > target), excess_ns=max(0, end - target))
        packets.append(entry)
    return packets


def totals(items):
    return {k: sum(item[k] for item in items) for k in COUNTS}


def worker_rows(plan, workers, binary):
    q = plan["qualification"]
    grouped = {arm: [] for arm in q["arms"]}
    ort = read_ort(plan)
    require(binary["stock"] != binary["library"], "control and treatment library")
    for i, (worker, spec) in enumerate(zip(workers, q["workers"], strict=True)):
        arm, *ids = spec
        native, _, option = mode(plan, arm)
        library = binary["stock" if native == "wheel" else "library"]
        require(worker["index"] == i and worker["status"] == "complete" and worker["arm"] == arm
                and worker["binary"] == {"library": library, "ort": ort} and worker["threads"] == 1,
                "binary or worker identity")
        require(all(number(worker[k]) and worker[k] > 0 for k in ("cpu_ns", "wall_ns", "peak_bytes", "import_ns"))
                and worker["wall_ns"] >= worker["import_ns"]
                and worker["cpu_ns"] >= sum(t["turn_cpu"] for t in worker["runs"]), "worker clocks")
        for index, trace in zip(ids, worker["runs"], strict=True):
            require(trace["variant"] == arm and type(trace["frontend"]) is int and trace["frontend"] == option,
                    "worker mode")
            row = observation(trace, q["ordered"][index], native)
            ns = row["ns"]
            ns["residual_cpu"] = ns["turn_cpu"] - ns["owner_cpu"] - ns["foreground_cpu"]
            require(ns["residual_cpu"] >= 0, "CPU attribution")
            row["identity"]["line_clock"] = line_clocks(trace["updates"])
            counts, times, signature = replay(trace, row)
            row.update(events=counts, native_ns=times, frontier=signature, packets=packet_records(trace, plan["design"]))
            grouped[arm].append(row)
    for i, rows in enumerate(zip(*grouped.values(), strict=True)):
        require({r["id"] for r in rows} == {q["ordered"][i]["id"]}
                and len({r["identity"]["pcm"] for r in rows}) == 1
                and rows[0]["identity"]["pcm"] != plan["source"]["exclude_prior_float32_sha256"], "PCM identity")
        recorded = {}
        for row in rows:
            for event in row["frontier"]:
                key = tuple(event[:7])
                require(recorded.setdefault(key, event) == event, "inconsistent native frontier")
    return grouped


def pooled(rows, workers, plan):
    packets = [p for row in rows for p in row["packets"]]
    slots = [p for p in packets if "group" in p]
    summary = totals(slots)
    groups = {}
    counts = plan["design"]["clocks"]["partition"]["counts"]
    for group in GROUPS:
        items = [p for p in slots if p["group"] == group]
        require(len(items) == counts[group], "deadline partition")
        groups[group] = totals(items) | {"n": len(items), "worst_ns": max(p["excess_ns"] for p in items),
                                        "ns": {k: stats([p[k] for p in items]) for k in (*CLOCKS, "excess_ns")}}
    require(len(rows) == 4 and len(workers) == 2 and len(slots) == counts["total"] and
            len(packets) == plan["design"]["inputs"]["packets_per_arm"] and
            summary["excess_ns"] == sum(r["ns"]["excess"] for r in rows) and
            all(summary[k] == sum(r[k] for r in rows) for k in COUNTS[:-1]), "coverage")
    native = {}
    for name in rows[0]["native_ns"]:
        durations = [v for r in rows for v in r["native_ns"][name]]
        native[name] = stats(durations) if durations else None
    return summary | {
        "packets": len(packets), "deadlines": len(slots), "groups": groups,
        "events": {k: sum(r["events"][k] for r in rows) for k in rows[0]["events"]},
        "ns": {k: stats([r["ns"][k] for r in rows]) for k in rows[0]["ns"]},
        "packet_ns": {k: stats([p[k] for p in packets]) for k in CLOCKS},
        "native_ns": native, "peak_reserved": max(r["peak_reserved"] for r in rows),
        "turn_cpu_ns": sum(r["ns"]["turn_cpu"] for r in rows),
        "workers_cpu_ns": sum(w["cpu_ns"] for w in workers),
        "workers": {k: stats([w[k] for w in workers]) for k in ("cpu_ns", "wall_ns", "import_ns", "peak_bytes")},
    }


def paired_groups(control, candidate):
    paired = {}
    for group in GROUPS:
        differences = []
        for a, b in zip(control, candidate, strict=True):
            left, right = ([p for p in r["packets"] if p.get("group") == group] for r in (a, b))
            left_counts, right_counts = totals(left), totals(right)
            delta = {k: right_counts[k] - left_counts[k] for k in COUNTS}
            for metric in COUNTS[:3]:
                changes = [y[metric] - x[metric] for x, y in zip(left, right, strict=True)]
                delta["new_" + metric] = changes.count(1)
                delta["rescued_" + metric] = changes.count(-1)
            differences.append(delta)
        paired[group] = {"by_clip": differences,
                         "delta": {k: sum(d[k] for d in differences) for k in differences[0]}}
    return paired


def comparison(plan, arm, grouped, aggregate):
    base, treatment = grouped[arm], grouped["early"]
    a, b = aggregate[arm], aggregate["early"]
    spec = plan["branch"]
    displacements = paired_groups(base, treatment)
    if arm == spec.get("also_require_D52_direct_against"):
        pair = direct(base, treatment, plan["gate"])
    else:
        pair = compare(base, treatment, plan["gate"])
        gates = pair["gates"]
        if arm in spec["absolute"]:
            gates.update(misses=a["misses"] > 0 and 10 * b["misses"] <= 9 * a["misses"],
                         excess=a["excess_ns"] > 0 and 5 * b["excess_ns"] <= 4 * a["excess_ns"],
                         turn_cpu=10 * b["turn_cpu_ns"] <= 11 * a["turn_cpu_ns"],
                         workers_cpu=10 * b["workers_cpu_ns"] <= 11 * a["workers_cpu_ns"])
        else:
            require(arm == spec["matched"], "comparison branch")
            gates.update(misses=b["misses"] < a["misses"], excess=b["excess_ns"] < a["excess_ns"],
                         turn_cpu=b["turn_cpu_ns"] <= a["turn_cpu_ns"],
                         workers_cpu=b["workers_cpu_ns"] <= a["workers_cpu_ns"],
                         either=b["either_misses"] <= a["either_misses"])
            eligible = displacements["eligible"]["delta"]
            gates.update(eligible_misses=eligible["misses"] < 0, eligible_excess=eligible["excess_ns"] < 0)
            for tag in ("anterior", "other"):
                delta = displacements[tag]["delta"]
                gates[tag] = delta["misses"] <= 0 and delta["excess_ns"] <= 0
            gates["new_anterior"] = displacements["anterior"]["delta"]["new_misses"] == 0
    denominators = a["misses"] > 0 and a["excess_ns"] > 0
    if arm == spec["matched"]:
        eligible = a["groups"]["eligible"]
        denominators = denominators and eligible["misses"] > 0 and eligible["excess_ns"] > 0
    pair["positive_denominator"] = denominators
    pair["groups"] = displacements
    pair["passed"] = all(pair["gates"].values())
    return pair


def summarize(plan, workers, build):
    grouped = worker_rows(plan, workers, build)
    aggregate = {arm: pooled(rows, [w for w in workers if w["arm"] == arm], plan) for arm, rows in grouped.items()}
    pairs = {arm: comparison(plan, arm, grouped, aggregate) for arm in grouped if arm != "early"}
    expected = plan["design"]["validation"]["candidate_counts_required"]
    occurrences = plan["design"]["schedule"]["occurrences_per_clip"]
    substitution = aggregate["early"]["events"] == expected and all(
        row["events"]["committed"] == n and not row["events"]["additional_encodes"]
        for row, n in zip(grouped["early"], occurrences, strict=True))
    inconclusive = not all(pairs[a]["positive_denominator"] for a in (*plan["branch"]["absolute"], plan["branch"]["matched"]))
    turns = {arm: [{k: row[k] for k in ("events", "valid", "deadlines", "misses", "foreground_misses", "either_misses",
                                         "ns", "native_ns", "packets_ns")} for row in rows]
             for arm, rows in grouped.items()}
    return {
        "study": "D53", "asr_only": True, "promotion": False, "exposed_inputs": 4,
        "branch": plan["branch"], "exposure": plan["source"]["exposure"], "attribution": plan["source"]["attribution"],
        "license": plan["source"]["license_url"], "substitution": substitution, "inconclusive": inconclusive,
        "qualified": substitution and not inconclusive and all(pair["passed"] for pair in pairs.values()),
        "aggregate": aggregate, "pairs": pairs, "turns": turns, "worker_sha256": [sha(encode(w)) for w in workers],
    }
