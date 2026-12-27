import argparse
import json
from collections import Counter

from policy_spoken_capture import BINDING, CHOICE, preflight, verify_inputs
from policy_spoken_data import (
    BASE, DATA, REGIONS, RUNS, SPLITS, acquire, digest, file_hash, locked_panel, read, write_new,
)
from policy_spoken_provenance import SOURCE
from policy_spoken_run import arms_for, requests, validated_rows
from policy_spoken_score import choose, evaluate, report


def evidence(inputs, rows):
    trials = {}
    for k, item in inputs.items():
        trials[k] = {
            "heard": item["heard"], "cue": item["cue"], "pcm": item["pcm_sha256"],
            "pcm16": item["pcm16_sha256"], "arms": {},
        }
    for r in rows:
        trials[r["key"]]["arms"][r["arm"]] = {
            k: r[k] for k in ("source", "request", "tokens", "capped", "reply")
        }
    return trials


def flatten(trials):
    return [
        {"key": key, "arm": arm, **record}
        for key, item in trials.items() for arm, record in item["arms"].items()
    ]


def score_trials(trials, panel, metadata, spec, arms):
    if len({t["pcm"] for t in trials.values()}) != len(trials):
        raise ValueError("Duplicate audio in scored panel")
    graded, blind = evaluate(
        panel, metadata, spec["selection"]["aliases"], trials, flatten(trials), arms,
    )
    return graded, blind


def select_candidate(graded, dev_outputs):
    return {
        "capture": file_hash(BINDING),
        "dev_outputs": file_hash(dev_outputs),
        "winner": choose(graded),
        "selection_counts": {
            arm: {
                field: sum(r[field] for r in graded if r["arm"] == arm)
                for field in ("first_hit", "unmatched_attempt", "nonresponse")
            }
            for arm in ("anchored", "compact")
        },
    }


def summary(trials, graded, arms, spec, codes):
    stats = report(graded, arms, spec["design"]["uncertainty"], codes)
    stats["trials_sha256"] = digest(json.dumps(trials, sort_keys=True))
    stats["codes_sha256"] = digest(json.dumps(codes, sort_keys=True))
    for arm in arms:
        stats["arms"][arm]["words"] = sum(len(t["arms"][arm]["reply"].split()) for t in trials.values())
        stats["arms"][arm]["predicted_tokens"] = sum(t["arms"][arm]["tokens"] for t in trials.values())
    stats["delivery"] = {
        "span_evidence": dict(Counter(
            tag for t in trials.values() for tag in t["cue"].rsplit('"', 1)[-1].split()
            if tag.startswith("evidence=")
        )),
        "word_focus": sum(" emphasis=w" in t["cue"] for t in trials.values()),
        "events": sum(" heard=" in t["cue"] for t in trials.values()),
        "high_urgency": sum(" urgency=high" in t["cue"] for t in trials.values()),
        "high_hesitation": sum(" hesitation=high" in t["cue"] for t in trials.values()),
        "distinct_questions": len({r["row"] for r in graded}),
        "distinct_heard": len({t["heard"] for t in trials.values()}),
        "distinct_blind_items": len({r["audit"] for r in graded}),
        "applicable": {
            arm: sum(t["arms"][arm]["request"] != t["arms"]["guarded"]["request"] for t in trials.values())
            for arm in arms
        },
        "changed_replies": {
            arm: sum(t["arms"][arm]["reply"] != t["arms"]["guarded"]["reply"] for t in trials.values())
            for arm in arms
        },
    }
    return stats


def save_trials(path, trials):
    with path.open("x") as out:
        for key, trial in sorted(trials.items()):
            out.write(json.dumps({"key": key, **trial}, ensure_ascii=False) + "\n")


def load_trials(path):
    trials = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        key = record.pop("key")
        if key in trials:
            raise ValueError("Duplicate trial")
        trials[key] = record
    return trials


def run(split, action):
    spec = preflight(scoring=True)
    acquire(DATA, spec["files"])
    all_items, metadata = locked_panel(spec)
    panel = [r for r in all_items if r["split"] == split]
    archive = BASE / f"{split}_trials.jsonl"
    result = BASE / f"{split}.json"
    codes = BASE / f"{split}_codes.json"
    if action == "verify":
        trials = load_trials(archive)
        dev = spec["design"]["development"]
        arms = dev if split == "dev" else [*dev[:2], read(CHOICE)["winner"]]
    else:
        arms = arms_for(split, spec)
        captured = verify_inputs()
        filtered = {f"{r['row']}/{t}": captured[f"{r['row']}/{t}"] for r in panel for t in REGIONS}
        jobs = list(requests(panel, filtered, arms))
        predictions = RUNS / f"{split}.jsonl"
        trials = evidence(filtered, validated_rows(predictions, jobs))
    originals = read(SOURCE)["pcm16"]
    if any(sample["pcm16"] != originals[key] for key, sample in trials.items()):
        raise ValueError("Archived PCM does not match official reader assignment")
    graded, blind = score_trials(trials, panel, metadata, spec, arms)
    if action == "mask":
        path = RUNS / f"{split}_blind.json"
        write_new(path, blind)
        print("blind unique replies", len(blind), path)
        return
    if action == "select":
        if split != "dev":
            raise ValueError("Select using development only")
        selection = select_candidate(graded, predictions)
        write_new(CHOICE, selection)
        print(selection)
        return
    if split == "dev" and choose(graded) != read(CHOICE)["winner"]:
        raise ValueError("Decision inconsistent with the frozen ranking")
    labels = read(codes)
    stats = summary(trials, graded, arms, spec, labels)
    if action == "archive":
        save_trials(archive, trials)
        write_new(result, stats)
    elif read(result) != stats:
        raise ValueError("Changed archived results")
    print(split, stats["asr"], stats["arms"], "trial hash", file_hash(archive))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("action", choices=("mask", "select", "archive", "verify"))
    args = parser.parse_args()
    run(args.split, args.action)
