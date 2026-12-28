import argparse
import itertools
import json
import math
import re

import numpy as np

from scripts import v6_reply_stream_benchmark as bench

PIN = re.compile("[0-9a-f]{64}")


def valid_rows(rows, stops):
    limit = bench.reply.PLAN["decoding"]["max_new_tokens"]
    schedule = bench.schedule()
    if len(rows) != len(schedule):
        raise ValueError("Incomplete scheduled replay")
    for (i, mode), row in zip(schedule, rows, strict=True):
        ids = row["tokens"]
        audio = mode == "audio"
        if (
            row["mode"] != mode
            or row["index"] != i
            or not 0 < len(ids) <= limit
            or any(type(k) is not int or k < 0 for k in ids)
            or any(k in stops for k in ids[:-1])
            or row["limited"] != (ids[-1] not in stops)
            or (row["limited"] and (len(ids) != limit or row["speakable"]))
            or not PIN.fullmatch(row["prompt_sha"])
            or row["prompt_length"] <= row["slots"]
            or not (
                (row["slots"] > 0 and PIN.fullmatch(row["features_sha"] or ""))
                if audio
                else row["slots"] == 0 and row["features_sha"] is None and row["slot_error"] == 0
            )
            or not 0 <= row["slot_error"] <= bench.PLAN["frames"]["max_abs"]
            or any(
                not math.isfinite(row[key]) or row[key] <= 0
                for key in ("first_s", "full_s", "cpu_s")
            )
        ):
            raise ValueError("Invalid scheduled replay")


def times(values):
    arr = np.asarray(values)
    return {
        "median": float(np.median(arr)),
        "p95": float(np.quantile(arr, 0.95)),
        "mean": float(np.mean(arr)),
    }


def timing(rows):
    return {
        "n": len(rows),
        "speakable": sum(r["speakable"] for r in rows),
        "limited": sum(r["limited"] for r in rows),
        "total_tokens": sum(len(r["tokens"]) for r in rows),
        "first_ms": times([r["first_s"] * 1000 for r in rows]),
        "full_ms": times([r["full_s"] * 1000 for r in rows]),
        "cpu_ms": times([r["cpu_s"] * 1000 for r in rows]),
        "tokens_per_s": sum(len(r["tokens"]) for r in rows) / sum(r["full_s"] for r in rows),
    }


def comparison(base, current):
    result = {"exact": True}
    same = ("index", "mode", "prompt_sha", "features_sha", "prompt_length", "slots")
    for old, new in zip(base, current, strict=True):
        if any(old[key] != new[key] for key in same):
            raise ValueError("Changed comparison inputs")
    for mode in ("audio", "text"):
        pairs = [(a, b) for a, b in zip(base, current, strict=True) if a["mode"] == mode]
        matched = [(a, b) for a, b in pairs if a["tokens"] == b["tokens"]]
        result[mode] = {
            "n": len(pairs),
            "exact": len(matched),
            "first_exact": sum(a["tokens"][0] == b["tokens"][0] for a, b in pairs),
            "full_speedups": sum(a["full_s"] > b["full_s"] for a, b in pairs),
            "exact_subset_full_ratio": times([a["full_s"] / b["full_s"] for a, b in matched])
            if matched
            else None,
        }
        result["exact"] &= len(matched) == len(pairs)
    return result


def score(name):
    modes = bench.PLAN["generation"]["modes"]
    pins = bench.reference(name)
    host = bench.runtime()
    choice = bench.PLAN["models"][name]
    checkpoint = bench.stream.DESIGN.with_name(choice["source"])
    digest = bench.ps.checked(checkpoint, pins[str(checkpoint)])["outputs"][choice["arm"] + ".pt"]
    stops = bench.stream.corpus.read("inputs")["stops"]
    records = {}
    metrics = {}
    for backend in modes:
        path = bench.output(name, backend)
        sha = bench.ps.digest(path)
        data = bench.ps.checked(path, sha)
        rows = data["rows"]
        valid_rows(rows, stops)
        if (
            data["encoder"] != name
            or data["backend"] != backend
            or data["pins"] != pins
            or data["runtime"] != host
            or data["stops"] != stops
            or data["weights"] != digest
            or len(data["disabled"]) != 2
            or data["disabled"] != data["restored"]
            or not all(data["disabled"])
            or rows[0]["tokens"] != data["warm"]["tokens"]
            or not all(0 < data[k] < math.inf for k in ("load_s", "attach_s", "validation_s"))
        ):
            raise ValueError("Changed settings, restore, setup or warmup")
        records[backend] = rows
        metrics[backend] = {
            "sha256": sha,
            "restored": 2,
            "changed_when_active": sum(
                a != b["tokens"] for a, b in zip(data["disabled"], rows[:2], strict=True)
            ),
            "max_slot_error": max(r["slot_error"] for r in rows),
            "load_s": data["load_s"],
            "attach_s": data["attach_s"],
            "validation_s": data["validation_s"],
            **{mode: timing([r for r in rows if r["mode"] == mode]) for mode in ("audio", "text")},
        }
    differences = {
        a + "_to_" + b: comparison(records[a], records[b])
        for a, b in itertools.combinations(modes, 2)
    }
    return {
        "encoder": name,
        "weights": digest,
        "pins": pins,
        "runtime": host,
        "metrics": metrics,
        "comparisons": differences,
        "split": "val",
        "benchmark": "separate_backend_processes_descriptive",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("encoder", choices=bench.PLAN["models"])
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    target = bench.stream.DESIGN.with_name("reply_stream_" + args.encoder + ".json")
    stats = score(args.encoder)
    if args.verify:
        if stats != bench.ps.checked(target, bench.ps.committed(target)):
            raise ValueError("Invalid aggregate")
    else:
        bench.ps.write_json(target, stats)
    print(json.dumps(stats["comparisons"]))
