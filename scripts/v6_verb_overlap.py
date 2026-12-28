from __future__ import annotations

import argparse
import json
from itertools import pairwise
from pathlib import Path

from scripts import reasoning_verbs_job as job


def worlds(rows):
    if not rows:
        raise ValueError("Empty public panel")
    items, histories = set(), set()
    for row in rows:
        if set(row) != job.wire.PUBLIC:
            raise ValueError("Unexpected public fields")
        parts = []
        for key in ("facts", "user", "history"):
            text = row[key]
            if not isinstance(text, str) or not (tokens := job.wire.normalized(text).split()):
                raise ValueError("Expected meaningful speech text")
            parts.append(tuple(tokens))
        items.add(tuple(parts[:2]))
        histories.add(parts[2])
    return items, histories


def features(item):
    return {(idx, *pair) for idx, part in enumerate(item) for pair in pairwise(("<", *part, ">"))}


def counts(reference, target):
    source, reference_histories = worlds(reference)
    held, target_histories = worlds(target)
    prior = [features(item) for item in source]
    scores = []
    for item in held:
        current = features(item)
        scores.append(
            max(2 * len(current & other) / (len(current) + len(other)) for other in prior)
        )

    def shared(i):
        known = {tuple(sorted(r[i])) for r in source}
        return sum(tuple(sorted(t[i])) in known for t in held)

    return {
        "reference_worlds": len(source),
        "target_worlds": len(held),
        "history_reused": len(reference_histories & target_histories),
        "fact_token_matches": shared(0),
        "user_token_matches": shared(1),
        "near_worlds": sum(v >= 0.8 for v in scores),
        "max_similarity": max(scores),
    }


def scan(pin, path, sha):
    plan, _, _, _ = job.verified(pin)
    rows = job.public_splits(path, sha, plan)
    held = rows["held"]
    report = {}
    for name in ("train", "dev"):
        reference = [{k: src[k] for k in job.wire.PUBLIC} for src in rows[name]]
        report[name] = counts(reference, held)
    return {
        "pin": pin,
        "public_sha256": sha,
        "measure": "max_role_tagged_word_bigram_dice_including_boundaries_per_distinct_facts_user_pair",
        "near_threshold": 0.8,
        "scope": "diagnostic_no_selection",
        "source": job.wire.sha(Path(__file__).read_bytes()),
        "against_held": report,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--pin", required=True)
    cli.add_argument("--public", type=Path, required=True)
    cli.add_argument("--public-sha256", required=True)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    result = scan(args.pin, args.public, args.public_sha256)
    target = job.controls.REGISTRY / "overlap.json"
    if args.verify:
        if job.wire.parse(job.controls.read(target)) != result:
            raise ValueError("Public panel audit differs")
    else:
        job.write(target, result)
    print(json.dumps(result["against_held"], sort_keys=True))
