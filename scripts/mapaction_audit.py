from __future__ import annotations

import datetime as dt
import json
import math
from collections import Counter
from time import perf_counter

from scripts.mapaction_data import (
    DIR,
    FOLDS,
    LOCK,
    OUT,
    ROOT,
    SOURCE,
    SPEC,
    WORK,
    report,
)
from scripts.mapaction_report import INPUTS, MAIN, compact, encode, freeze
from scripts.maptask_download import checksum, read_checked, save

LOCK_SHA = "23f4a55526451dc48483f1f7730ba38ab114e18ca2338611d8e1d038727a7a4f"
DEV_SHA = "30043f9e9246d2e59a5c42f0abe9b8fd9eb46154e405b0ef5f08e40d3caa1ba0"
OUTPUT = DIR / "mapaction_audit.json"


def check_counts(metrics, actions):
    overall = metrics["all"]
    bins = metrics["per_act"]
    if set(bins) != set(SPEC["targets"]["act_order"]) or set(actions) - {-1, 0, 1}:
        raise ValueError("Action inventory")
    for column, call in (
        ("n", len(actions)),
        ("request_calls", actions.count(1)),
        ("ack_calls", actions.count(0)),
        ("abstentions", actions.count(-1)),
    ):
        if (
            call != overall[column]
            or sum(v[column] for v in bins.values()) != call
            or sum(v[column] for v in metrics["per_group"].values()) != call
        ):
            raise ValueError("Aggregate count mismatch")
    positive = set(SPEC["targets"]["request"])
    req = sum(bins[a]["n"] for a in positive)
    hits = sum(bins[a]["request_calls"] for a in positive)
    other = {k: v for k, v in bins.items() if k not in positive | {"acknowledge"}}
    rest = sum(v["n"] for v in other.values())
    expected = {
        "request_recall": hits / req,
        "true_request": hits,
        "other_to_request": sum(v["request_calls"] for v in other.values()) / rest,
        "nonrequest_to_request": (overall["request_calls"] - hits) / (len(actions) - req),
        "other_to_ack": sum(v["ack_calls"] for v in other.values()) / rest,
        "instruction_to_request": bins["instruct"]["request_calls"] / bins["instruct"]["n"],
    }
    if overall["request_calls"]:
        expected["request_precision"] = hits / overall["request_calls"]
    if any(not math.isclose(overall[k], v, abs_tol=1e-10) for k, v in expected.items()):
        raise ValueError("False-alarm or precision mismatch")
    for p in metrics["matched"].values():
        if (
            p["n"] != p["both_covered"] + p["either_abstained"]
            or p["both_right"] + p["both_wrong"] > p["both_covered"]
        ):
            raise ValueError("Pair coverage arithmetic")
    return {k: v["request_calls"] for k, v in bins.items() if k not in positive}


def timing():
    records = [json.loads(line) for line in (OUT / "timings.jsonl").read_bytes().splitlines()]
    join = [i for i, r in enumerate(records) if "--lock-sha" in r["job"] and r["returncode"] == 0]
    if len(join) != 1:
        raise ValueError("Unexpected join count")
    trial = records[: join[0] + 1]
    successful = [r for r in trial if not r["returncode"] and not r["stop"]]
    fit = [r for r in successful if "scripts.mapaction_fit" in r["job"]]
    cuts = [r for r in successful if "scripts.mapaction_calibrate" in r["job"]]
    want = {(arm, q) for arm in SPEC["arms"] for q in FOLDS}
    if Counter((r["output"]["arm"], r["output"]["group"]) for r in fit) != Counter(want) or Counter(
        r["output"]["arm"] for r in cuts
    ) != Counter(SPEC["arms"].keys()):
        raise ValueError("Missing or repeated run")
    if not all(
        v["peak"] < 176
        and v["swap"] < 16
        and v["available"] >= 6.8
        and v["swap_free"] >= 350
        and v["free_and_purgeable_mib"] >= 330
        and v["backed_mib"] >= 4000
        for v in successful
    ):
        raise ValueError("Guard failed")
    if trial[-1]["output"]["sha256"] != DEV_SHA or trial[-2]["output"]["sha256"] != LOCK_SHA:
        raise ValueError("Seal order changed")

    def summary(data):
        return {
            "jobs": len(data),
            "first_ended": data[0]["utc"],
            "last_ended": data[-1]["utc"],
            "wall_seconds": round(sum(r["elapsed"] for r in data), 4),
            "peak_mib": max(r["peak"] for r in data),
            "max_swap_growth_mib": max(r["swap"] for r in data),
        }

    return {
        "fit": summary(fit),
        "calibrate": summary(cuts),
        "audio": summary([r for r in successful if "scripts.mapaction_audio" in r["job"]]),
        "interrupted": [
            {k: r[k] for k in ("utc", "job", "peak", "stop", "swap")} for r in trial if r["stop"]
        ],
        "latency_columns": ["n", "p50_us", "p95_us", "p99_us"],
        "head_latency_after_features_excluding_thresholds": {
            v["output"]["arm"]: v["output"]["timed_head_us"] for v in fit if not v["output"]["group"]
        },
        "seal": trial[-2]["utc"],
        "join": trial[-1]["utc"],
        "join_count": 1,
    }


def audit():
    lock = freeze()
    if read_checked(LOCK, LOCK_SHA) != encode(lock):
        raise ValueError("Lock changed")
    dev = DIR / "mapaction_dev.json"
    frozen = read_checked(dev, DEV_SHA)
    readout = json.loads(frozen)
    path = OUT / "metrics.json"
    body = json.loads(read_checked(path, readout["full_sha"]))
    if encode(compact(body, checksum(path))) != frozen:
        raise ValueError("The published readout differs from saved aggregate metrics")
    table = json.loads(read_checked(SOURCE, INPUTS))
    ledger = json.loads(read_checked(OUT / "inputs.json", table["sources"]))
    for filename, sha in ledger.items():
        if filename.split("/")[0] not in SPEC["parts"] or checksum(WORK / "embeddings" / filename) != sha:
            raise ValueError("Source block changed")
    errors = {}
    for arm, sign in lock["scores"].items():
        data = json.loads(read_checked(OUT / "predictions" / (arm + ".json"), sign))
        for key, variant in data["scores"].items():
            name = arm if key == "dev" else f"{arm}/{key}"
            errors[name] = check_counts(body["full"][name], variant["actions"][MAIN])
    prefix = "PYTHONPATH=scripts .venv/bin/python -S -m scripts.mapaction_guard "
    paths = [
        DIR / "mapaction_protocol.json",
        SOURCE,
        LOCK,
        dev,
        path,
        ROOT / "scripts/mapaction_guard.py",
        ROOT / "scripts/mapaction_audit.py",
    ]
    return {
        "artifacts": [
            {
                "path": str(p.relative_to(ROOT)),
                "sha256": checksum(p),
                "mtime_utc": dt.datetime.fromtimestamp(p.stat().st_mtime, dt.UTC).isoformat(
                    timespec="seconds"
                ),
            }
            for p in paths
        ],
        "commands": [
            prefix + stage for stage in ("tests", "audio", "fit", "calibrate", "report", "join", "audit")
        ],
        "timing": timing(),
        "source_blocks": len(ledger),
        "verified_variants": len(errors),
        "false_requests_by_act": errors,
        "partitions": SPEC["parts"],
        "test_joins": 0,
        "decision": readout["checks"],
        "passes": readout["passes"],
    }


if __name__ == "__main__":
    start = perf_counter()
    result = audit()
    save(OUTPUT, encode(result))
    report(
        start,
        sha256=checksum(OUTPUT),
        variants=result["verified_variants"],
        blocks=result["source_blocks"],
        joins=result["timing"]["join_count"],
    )
