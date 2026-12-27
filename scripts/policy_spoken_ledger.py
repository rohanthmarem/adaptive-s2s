import argparse
import json
from types import SimpleNamespace

from policy_spoken_arms import ARMS, prepare
from policy_spoken_capture import BINDING, CHOICE, FREEZE, preflight, verify_inputs
from policy_spoken_data import BASE, PANEL, RUNS, SPLITS, digest, file_hash, read, write_new
from policy_spoken_report import load_trials
from policy_spoken_run import requests

LEDGER = BASE / "ledger.json"


def pack():
    captured = verify_inputs()
    result = {
        "headers": {
            key: [r["source_rate"], r["samples"], r["audio_sha256"]]
            for key, r in captured.items()
        },
        "test_outputs": file_hash(RUNS / "test.jsonl"),
    }
    for split in SPLITS:
        path = RUNS / f"{split}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        result[split] = [[r.get("prompt_tokens"), r["seconds"]] for r in rows]
    return result


def restore_inputs(headers, trials, settings):
    if headers.keys() != trials.keys():
        raise ValueError("Incomplete capture ledger")
    captured = {}
    for key, (rate, samples, payload) in headers.items():
        t = trials[key]
        captured[key] = {
            "key": key, "source_rate": rate, "samples": samples, "audio_sha256": payload,
            "pcm16_sha256": t["pcm16"], "pcm_sha256": t["pcm"],
            "heard": t["heard"], "cue": t["cue"],
            "requests": {arm: prepare(settings, t["heard"], t["cue"], arm) for arm in ARMS},
        }
    return captured


def restore_rows(schedule, trials, extras):
    for (meta, job), (length, seconds) in zip(schedule, extras, strict=True):
        archived = trials[meta["key"]]["arms"][meta["arm"]]
        if any(archived[k] != meta[k] for k in ("request", "source")):
            raise ValueError("Archived request differs from the reconstructed prompt")
        result = {"reply": archived["reply"], "tokens": archived["tokens"], "cached": 0}
        if job["prompt"]:
            if length is None or length <= 0 or result["tokens"] <= 0:
                raise ValueError("Missing cold prediction")
            result["prompt_tokens"] = length
        elif length is not None or result["tokens"] or result["reply"] != job["direct"]:
            raise ValueError("Changed direct response")
        yield meta | result | {"capped": archived["capped"], "seconds": seconds}


def check_lines(records, expected):
    if digest("".join(json.dumps(r, allow_nan=False) + "\n" for r in records)) != expected:
        raise ValueError("Replayed evidence hash mismatch")


def verify(ledger, spec):
    capture, choice = read(BINDING), read(CHOICE)
    if capture["freeze"] != file_hash(FREEZE) or choice["capture"] != file_hash(BINDING):
        raise ValueError("Broken development or capture binding")
    trials = {k: v for s in SPLITS for k, v in load_trials(BASE / f"{s}_trials.jsonl").items()}
    settings = SimpleNamespace(**spec["runtime"]["settings"], planner=None, check=None, join_unspoken=False)
    inputs = restore_inputs(ledger["headers"], trials, settings)
    check_lines(inputs.values(), capture["inputs"])
    for split in SPLITS:
        panel = [r for r in read(PANEL)["questions"] if r["split"] == split]
        dev = spec["design"]["development"]
        arms = dev if split == "dev" else [*dev[:2], choice["winner"]]
        jobs = requests(panel, inputs, arms)
        rows = restore_rows(jobs, trials, ledger[split])
        check_lines(rows, choice["dev_outputs"] if split == "dev" else ledger["test_outputs"])
    print("reconstructed", len(inputs), "captures", len(ledger["dev"]), "dev", len(ledger["test"]), "test")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    spec = preflight(scoring=True)
    ledger = pack() if args.pack else read(LEDGER)
    verify(ledger, spec)
    if args.pack:
        write_new(LEDGER, ledger)
