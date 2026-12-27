from __future__ import annotations

import argparse
import os
import resource
from pathlib import Path

import decode_release_guard as guard
import decode_whisper_pilot as pilot
from decode_whisper_probe import summarize
from decode_whisper_study import DEST, PREFETCH, ROOT, pcm, prompt_timings, read
from spoken_reasoning import digest, encode, sha, write_json

HERE = Path(__file__).resolve()
RAW = ROOT / "out/decode/whisper/confirmation"
FIRST = DEST.with_name("pilot.json")
LOCK = DEST.with_name("confirmation.json")
REGISTERED = "4227806f76259bc20fb48954ab0c5b5092a8d93a732deab2bea08b4c6c7c0a91"
GROUP = "WHISPER_CONFIRMATION_GROUP"


def key(row):
    return row["meeting"], row["tick"]


def item(row, order):
    meeting, tick = key(row)
    return {"meeting": meeting, "tick": tick, "order": order, "pcm16_sha256": sha(pcm(meeting, tick))}


def protocol():
    prior = read(FIRST)
    if digest(DEST) != REGISTERED or prior["protocol_sha256"] != REGISTERED:
        raise ValueError("Changed primary registration")
    if prior["summary"] != summarize(prior["rows"], prompt_timings()) or prior["summary"]["gross_ms"] < 100:
        raise ValueError("Primary screening gate failed")
    seed = read(DEST)["evidence"]["pilot"][1:]
    if list(map(key, prior["rows"])) != list(map(key, seed)):
        raise ValueError("Unmatched primary samples")
    trials = read(PREFETCH)["trials"]
    seen = set(map(key, seed))
    remaining = [r for r in trials if r["off"]["confirmed"] and key(r) not in seen]
    if len(remaining) != 26 or len(set(map(key, remaining))) != 26:
        raise ValueError("Expected all 26 remaining accepted development pauses")
    warm = item(next(r for r in trials if not r["off"]["confirmed"] and r["tick"] >= 100), "warm")
    order = ("AB", "BA", "BA", "AB") * 7
    cases = [item(r, arm) for r, arm in zip([*remaining, seed[0], seed[2]], order, strict=True)]
    return {
        "primary_protocol": REGISTERED,
        "primary_result": digest(FIRST),
        "runner_sha256": digest(HERE),
        "source_sha256": digest(PREFETCH),
        "subset": "all_unpaired_accepted_development_pauses_in_archive_order_including_prior_warmup",
        "n": 26,
        "extra": "first_and_third_pilot_reversed_order_excluded_from_unique_estimates",
        "gate": "no_live_integration_if_gross_or_75pct_route_40ms_miss_below_100ms",
        "sensitivity": "no_contention_no_credit_for_misses_independent_prior_q2_prompt_times",
        "batches": [[warm, *cases[i : i + 4]] for i in range(0, len(cases), 4)],
    }


def config(index):
    controls = read(LOCK)
    if controls["runner_sha256"] != digest(HERE) or not 0 <= index < len(controls["batches"]):
        raise ValueError("Unregistered confirmation")
    return {"registration": digest(LOCK), "index": index, "evidence": {"pilot": controls["batches"][index]}}


def setup(index, *, create=False):
    settings = config(index)
    location = RAW / f"batch-{index}.json"
    if create and not location.exists():
        write_json(location, settings)
    if read(location) != settings:
        raise ValueError("Changed pilot batch")
    pilot.DEST = location
    pilot.PILOT = HERE
    pilot.RESULT = RAW / f"result-{index}.json"


def prepare(freeze):
    expected = protocol()
    if freeze and not LOCK.exists():
        write_json(LOCK, expected)
    if read(LOCK) != expected:
        raise ValueError("Changed confirmation plan")
    for index in range(len(expected["batches"])):
        setup(index, create=True)
    print(encode({"sha256": digest(LOCK), "n": expected["n"], "batches": len(expected["batches"])}))


def measure(index):
    os.environ[GROUP] = str(index)
    setup(index)
    pilot.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "verify", "measure", "worker"))
    parser.add_argument("--batch", type=int, choices=range(7))
    args = parser.parse_args()
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    if args.action == "worker":
        setup(int(os.environ[GROUP]))
        pilot.worker()
    elif args.action == "measure":
        if args.batch is None:
            parser.error("A single batch is required")
        measure(args.batch)
    else:
        guard.CAP_MIB = 96
        resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
        guard.run(lambda: prepare(args.action == "freeze"))
