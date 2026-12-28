import argparse
import json
import subprocess
import sys
from collections import defaultdict

from scripts import policy_reply_audit as original
from scripts import policy_reply_scale_export as export
from scripts.policy_reply_mask import (
    PHASES,
    AuditError,
    canonical,
    display,
    display_key,
    fingerprint,
    parse,
    read_codes,
    require,
    screened,
    sha,
    unmask,
    validate_codes,
)
from scripts.policy_reply_scale_metrics import score


def release(branch, export_sha):
    require(export.digest(export_sha), "Parent export SHA256 required")
    raw = export.EXPORT.read_bytes()
    require(sha(raw) == export_sha, "Unreleased or changed export")
    payload = parse(raw)
    require(payload["branch"] == branch, "Incorrect branch")
    evidence = export.upstream(branch, payload["locks"]["test"])
    locks, _, reference, previous, ballots, baseline = evidence
    replies = payload["replies"]
    require(
        payload == export.package(branch, locks, previous, reference, replies),
        "Changed public projection",
    )
    data = {
        "test": previous["test"],
        "replies": replies | {export.BASELINE: previous["replies"]["paired"]},
        "train": previous["train"],
    }
    binding = {"branch": branch, "export": export_sha, "locks": locks}
    return data, binding, unmask(previous, ballots), baseline, reference


def partition(data, previous):
    earlier = {fingerprint(key): key for key in previous}
    require(len(earlier) == len(previous), "Prior hash collision")
    keys = {}
    for result in data["replies"].values():
        for clip, text in zip(data["test"]["clips"], result["texts"], strict=True):
            key = display_key(clip, text)
            digest = fingerprint(key)
            require(
                earlier.get(digest, key) == keys.setdefault(digest, key) == key,
                "Display hash collision",
            )
    prior = {k: previous[key] for k, key in keys.items() if k in earlier}
    novel = [key for k, key in keys.items() if k not in prior and not screened(key[2])]
    carried = {keys[k]: codes for k, codes in prior.items()}
    return novel, carried


def mask(novel, phase):
    require(phase in PHASES, "Unknown review phase")
    ordered = sorted(novel, key=lambda key: fingerprint([export.RULES["schema"], phase, key]))
    return {f"{phase[0].upper()}{i:04d}": key for i, key in enumerate(ordered, 1)}


def joined(binding, novel, phase):
    locked = {}
    binding = dict(binding)
    for name in PHASES:
        if name == phase:
            break
        raw = original.committed(export.DIRECTORY / f"{name}.json")
        receipt = parse(raw)
        expected = original.ballot(binding, name, mask(novel, name), receipt["codes"])
        require(receipt == expected, "Changed scale grades or mask")
        binding[name] = sha(raw)
        locked[name] = receipt["codes"]
    return binding, locked


def combine(novel, carried, locked):
    indexed = []
    for phase in PHASES:
        rows = mask(novel, phase)
        validate_codes(rows, phase, locked[phase])
        indexed.append({key: locked[phase][ident] for ident, key in rows.items()})
    require(not carried.keys() & set(novel) and len(set(novel)) == len(novel), "Duplicate review")
    return carried | {key: tuple(values[key] for values in indexed) for key in novel}


def failures(grades):
    rules = export.RULES["review"]["blind_inventory"]
    categories = defaultdict(list)
    for key, (code, fits) in grades.items():
        move, flag = code
        marked = {
            "invented_cause": flag in "CB",
            "event_or_false_premise": flag in "FB",
            "flagged_question": move == "Q" and flag in "CFB",
            "generic": move == "G",
            "echo": move == "E",
            "irrelevant": move == "I",
            "nonanswer": move == "N",
            "possible_overread": "O" in fits,
            "possible_mismatch": "M" in fits,
        }
        require(list(marked) == rules["categories"], "Changed diagnostic taxonomy")
        for kind, present in marked.items():
            if present:
                categories[kind].append(key)
    records = {
        kind: {
            "contexts": len({key[:2] for key in categories[kind]}),
            "distinct": len(categories[kind]),
            "keys": sorted(map(fingerprint, categories[kind])),
        }
        for kind in rules["categories"]
    }
    minimum = rules["minimum_distinct_contexts"]
    eligible = [key for key, value in records.items() if value["contexts"] >= minimum]
    eligible.sort(key=lambda name: (-records[name]["contexts"], -records[name]["distinct"], name))
    return {
        "unique_graded": len(grades),
        "categories": records,
        "shortlist": eligible[: rules["maximum"]],
    }


def save(name, value):
    path = export.DIRECTORY / f"{name}.json"
    raw = (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
    print(canonical({"receipt": str(path), "sha256": sha(raw)}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", choices=export.BRANCHES, required=True)
    parser.add_argument("--sha256", required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    view = commands.add_parser("view")
    view.add_argument("phase", choices=PHASES)
    view.add_argument("--start", type=int, default=1)
    view.add_argument("--count", type=int, default=100)
    commands.add_parser("seal").add_argument("phase", choices=PHASES)
    for action in ("inventory", "score", "verify"):
        commands.add_parser(action).set_defaults(phase="score")
    args = parser.parse_args()
    data, binding, previous, baseline, reference = release(args.branch, args.sha256)
    novel, carried = partition(data, previous)
    binding, locked = joined(binding, novel, args.phase)
    if args.phase in PHASES:
        rows = mask(novel, args.phase)
        if args.action == "seal":
            codes = read_codes(sys.stdin.read())
            save(args.phase, original.ballot(binding, args.phase, rows, codes))
            return
        require(1 <= args.start <= max(1, len(rows)) and args.count > 0, "Invalid range")
        print(canonical({"phase": args.phase, "count": len(rows), "mask": fingerprint(rows)}))
        for i, item in enumerate(display(rows), 1):
            if args.start <= i < args.start + args.count:
                print(canonical(item))
        return
    grades = combine(novel, carried, locked)
    inventory = {"binding": dict(binding), **failures(grades)}
    if args.action == "inventory":
        save("inventory", inventory)
        return
    raw = original.committed(export.DIRECTORY / "inventory.json")
    require(parse(raw) == inventory, "Changed blind diagnostic inventory")
    binding["inventory"] = sha(raw)
    prior = {fingerprint(key) for key in carried}
    result = {"binding": binding, **score(data, grades, prior, baseline, reference)}
    if args.action == "verify":
        raw = original.committed(export.DIRECTORY / "score.json")
        require(parse(raw) == result, "Changed semantic results")
        print(canonical({"verified": sha(raw)}))
    else:
        save("score", result)


if __name__ == "__main__":
    try:
        main()
    except AuditError as exc:
        sys.exit(str(exc))
    except (OSError, subprocess.CalledProcessError, KeyError, TypeError, ValueError, IndexError):
        sys.exit("Input unavailable, malformed, uncommitted or destination already sealed")
