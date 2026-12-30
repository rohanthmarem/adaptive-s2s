import argparse
import json
import math
from statistics import median

from scripts.decode_d51 import digest, require, sha


D51 = "6c937a336b9f54f7b5d0b6355662aaefcd0bd0fc5516dfa5049d19187aee7f45"
PLANS = {
    "D51": "c93f97607547f72472d88ca1eacb5e1d342fcd6829b7d10c0525fc3c4c62ad4a",
}
ARMS = {
    "D51": ("wheel", "rebuilt", "staged"),
    "D52": ("wheel", "rebuilt", "staged", "parked_staged", "parked"),
}


def count(x):
    require(type(x) is int and x >= 0, "invalid nonnegative integer")
    return x


def measure(row, n):
    p50, p95 = row["p50"], count(row["p95"])
    high, total = count(row["maximum"]), count(row["total"])
    require(count(row["n"]) == n and type(p50) in (float, int) and math.isfinite(p50)
            and 0 <= p50 <= p95 <= high <= total <= n * high and (n != 4 or high == p95), "invalid timing summary")
    return row


def compact(row, workers):
    deadlines, missed, front, either = (count(row[k]) for k in (
        "deadlines", "misses", "foreground_misses", "either_misses",
    ))
    require(deadlines == 392 and max(front, missed) <= either <= min(deadlines, missed + front),
            "next-arrival denominator or miss count")
    clocks = {k: measure(row["ns"][k], 4) for k in (
        "turn_cpu", "foreground_cpu", "owner_cpu", "excess", "worst", "eof_recognition", "setup",
    )}
    cpu, owner, foreground = (clocks[k]["total"] for k in ("turn_cpu", "owner_cpu", "foreground_cpu"))
    require(0 < owner + foreground <= cpu and len(workers) == 2, "invalid CPU attribution")
    return {
        "deadlines": deadlines, "misses": missed, "foreground_misses": front, "either_misses": either,
        "excess_ns": clocks["excess"]["total"], "worst_ns": clocks["worst"]["maximum"],
        "eof_p50_ns": clocks["eof_recognition"]["p50"], "eof_worst_ns": clocks["eof_recognition"]["maximum"],
        "setup_p50_ns": clocks["setup"]["p50"], "completion_p95_ns": measure(row["packet_ns"]["completion"], 396)["p95"],
        "turn_cpu_ns": cpu, "foreground_cpu_ns": foreground, "owner_cpu_ns": owner,
        "residual_cpu_ns": cpu - owner - foreground,
        "workers_cpu_ns": sum(count(w["cpu_ns"]) for w in workers),
        "workers_wall_ns": sum(count(w["wall_ns"]) for w in workers),
        "workers_import_ns": sum(count(w["import_ns"]) for w in workers),
        "peak_worker_bytes": max(count(w["peak_bytes"]) for w in workers),
    }


def totals(row):
    return dict(cpu=row["turn_cpu_ns"], misses=row["misses"], foreground=row["foreground_misses"],
                excess=row["excess_ns"], worst=row["worst_ns"])


def comparison(pair, source, base, target, candidate, direct=False):
    a, b = totals(base), totals(candidate)
    require(pair["control"] == a and pair["candidate"] == b and isinstance(pair["mismatches"], list),
            "comparison totals")
    delta = pair["delta_ns"]
    for key in ("turn_cpu", "eof_recognition", "excess"):
        require(len(delta[key]) == 4 and all(type(x) is int for x in delta[key])
                and sum(delta[key]) == target["ns"][key]["total"] - source["ns"][key]["total"],
                "invalid matched differences")
    eof, excess = delta["eof_recognition"], delta["excess"]
    improved = sum(v < 0 for v in excess)
    gates = {
        "identity": not pair["mismatches"],
        "misses": a["misses"] > 0 and 10 * b["misses"] <= (10 if direct else 9) * a["misses"],
        "excess": a["excess"] > 0 and 5 * b["excess"] <= (5 if direct else 4) * a["excess"],
        "worst": b["worst"] - a["worst"] <= 10_000_000,
        "median_eof": median(eof) <= 10_000_000,
        "worst_eof": max(eof) <= 25_000_000,
        "turn_cpu": b["cpu"] < a["cpu"] if direct else 10 * b["cpu"] <= 11 * a["cpu"],
        "foreground": b["foreground"] <= a["foreground"],
    }
    if not direct:
        gates["paired"] = improved >= 3
    require(gates == pair["gates"] and all(type(x) is bool for x in pair["gates"].values())
            and pair["passed"] is all(gates.values()), "screen gate drift")
    return {
        "identity": gates["identity"], "mismatches": len(pair["mismatches"]),
        "failed": sorted(k for k, passed in gates.items() if not passed),
        "paired_eof_p50_ns": median(eof), "paired_eof_worst_ns": max(eof),
        "paired_excess_improved": improved, "paired_cpu_p50_ns": median(delta["turn_cpu"]),
    }


def project(screen):
    study = screen["study"]
    arms = ARMS[study]
    candidate = "staged" if study == "D51" else "parked_staged"
    controls = set(arms) - {candidate}
    require(screen["asr_only"] is True and screen["promotion"] is False and screen["exposed_inputs"] == 4
            and set(screen["aggregate"]) == set(arms) and set(screen["pairs"]) == controls, "ASR population")
    workers = screen["workers"]
    require([w["arm"] for w in workers] == [*arms, *reversed(arms)]
            and all(w["index"] == i and w["threads"] == 1 and w["status"] == "complete"
                    for i, w in enumerate(workers)), "ASR workers")
    raw = screen["aggregate"]
    rows = {arm: compact(raw[arm], [w for w in workers if w["arm"] == arm]) for arm in arms}
    pairs = {
        arm: comparison(screen["pairs"][arm], raw[arm], rows[arm], raw[candidate], rows[candidate], arm == "staged")
        for arm in arms if arm != candidate
    }
    require(screen["qualified"] is all(not p["failed"] for p in pairs.values()), "qualification")
    return {
        "study": study, "exposed_inputs": 4, "samples_per_arm": 504800, "packet_count_per_arm": 396,
        "origin": "scheduled_end_of_input", "completion_origin": "scheduled_packet_arrival",
        "asr_only": True, "promotion": False, "qualified": screen["qualified"],
        "arms": rows, "comparisons": pairs,
    }


def aggregate(study):
    if study == "D51":
        from scripts import decode_d51 as experiment
        expected = D51
        require(digest(experiment.PLAN) == PLANS[study], "unregistered D51 plan")
    else:
        from scripts import decode_d52 as experiment
        checked = experiment.result("verify")
        require(checked["recomputed_from_packet_receipts"] is True, "missing D52 replay")
        expected = checked["asr_sha256"]
    path = experiment.OUTPUT / "asr/receipt.json"
    require(path.resolve() == path.absolute() and path.is_file(), "redirected ASR evidence")
    raw = path.read_bytes()
    require(sha(raw) == expected, "ASR receipt drift")
    source = json.loads(raw)
    plan = experiment.protocol()
    require(source["plan"] == digest(experiment.PLAN) and source["stage"] == "asr"
            and source["status"] == "complete", "unverified ASR receipt")
    return project(source["data"]["screen"]) | {
        "plan_sha256": source["plan"], "protocol_sha256": experiment.FROZEN, "asr_sha256": expected,
        "exposure": plan["source"]["exposure"], "attribution": plan["source"]["attribution"],
        "license": plan["source"]["license_url"],
    }


def publish(path, data, *, create):
    require(path.resolve() == path.absolute(), "redirected ASR summary")
    raw = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if create and not path.exists():
        with path.open("xb") as handle:
            handle.write(raw)
    require(path.read_bytes() == raw, "different ASR summary")
    return sha(raw)


def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("study", choices=("d51", "d52"))
    parser.add_argument("action", choices=("export", "verify"))
    args = parser.parse_args()
    path = Path("experiments/decode") / args.study / "summary.json"
    print(publish(path, aggregate(args.study.upper()), create=args.action == "export"))


if __name__ == "__main__":
    main()
