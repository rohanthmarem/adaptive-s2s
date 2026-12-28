import argparse
import json
import subprocess
import sys
from collections import Counter

from scripts import policy_reply_audit as original
from scripts import policy_reply_lora_export as export
from scripts import policy_reply_scale as prior
from scripts.policy_reply_lora_metrics import score
from scripts.policy_reply_mask import (
    LABELS,
    PHASES,
    AuditError,
    canonical,
    display,
    fingerprint,
    parse,
    read_codes,
    require,
    sha,
    validate_codes,
)

RULES = export.RULES


def release(branch, export_sha):
    require(export.previous.digest(export_sha), "Parent export SHA256 required")
    raw = export.EXPORT.read_bytes()
    require(sha(raw) == export_sha, "Unreleased or modified projection")
    payload = parse(raw)
    require(
        set(payload) == set(export.RELEASE["keys"])
        and payload["schema"] == RULES["schema"] and payload["branch"] == branch,
        "Wrong projection schema or branch",
    )
    declared = payload["locks"]
    evidence = export.upstream(branch, declared["test"], declared["prior_export"])
    locks, _, reference, base, previous, baseline = evidence
    replies = payload["replies"]
    expected = export.package(branch, locks, base, reference, replies)
    require(raw == (canonical(expected) + "\n").encode(), "Invalid public projection")
    data = base | {"replies": replies | base["replies"]}
    binding = {"branch": branch, "export": export_sha, "locks": locks}
    return data, binding, previous, baseline, reference


def mask(novel, phase):
    require(phase in PHASES, "Unknown ballot phase")
    require(len(set(novel)) == len(novel), "Duplicate identities in novel pool")

    def order(salt, key):
        return fingerprint([RULES["schema"], phase, salt, key])

    keys = sorted(novel, key=lambda key: order("order", key))
    repeated = set(sorted(keys, key=lambda key: order("repeat", key))[:RULES["review"]["repeats"]])
    sequence = []
    for i, key in enumerate(keys):
        sequence.append(key)
        other = keys[(i + len(keys) // 2) % len(keys)]
        if other in repeated:
            sequence.append(other)
    return {f"{phase[0].upper()}{i:04d}": key for i, key in enumerate(sequence, 1)}


def unmask(rows, phase, codes):
    require(list(rows) == list(codes), "Missing or reordered ballot")
    validate_codes(rows, phase, codes)
    first, again = {}, {}
    for ident, key in rows.items():
        code = codes[ident]
        require(key not in again, "Triple display")
        if key in first:
            again[key] = code
        else:
            first[key] = code
    require(len(again) == min(len(first), RULES["review"]["repeats"]), "Missing repeats")
    fields = ("move", "fact") if phase == "content" else LABELS
    agreement = {
        "displays": len(rows),
        "unique": len(first),
        "repeated": len(again),
        "unknown": sum("?" in c for c in first.values()),
        "same_code": sum(first[key] == code for key, code in again.items()),
        "field_transitions": {
            name: dict(Counter(first[key][i] + code[i] for key, code in again.items()))
            for i, name in enumerate(fields)
        },
    }
    return first, agreement


def combine(novel, carried, locked):
    require(not carried.keys() & set(novel), "Prior identities cannot be rated again")
    require(set(locked) == set(PHASES), "Incomplete ballots")
    grades, agreement = {}, {}
    for phase in PHASES:
        rows = mask(novel, phase)
        grades[phase], agreement[phase] = unmask(rows, phase, locked[phase])
    result = carried | {key: tuple(grades[phase][key] for phase in PHASES) for key in novel}
    return result, agreement


def joined(binding, novel, phase):
    binding = dict(binding)
    locked = {}
    for name in PHASES:
        if name == phase:
            break
        raw = original.committed(export.DIRECTORY / f"{name}.json")
        receipt = parse(raw)
        rows = mask(novel, name)
        unmask(rows, name, receipt["codes"])
        expected = original.ballot(binding, name, rows, receipt["codes"])
        require(receipt == expected, "Changed grade receipt or mask")
        binding[name] = sha(raw)
        locked[name] = receipt["codes"]
    return binding, locked


def save(name, value):
    path = export.DIRECTORY / f"{name}.json"
    raw = (json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
    print(canonical({"receipt": str(path), "sha256": sha(raw)}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", choices=export.previous.BRANCHES, required=True)
    parser.add_argument("--sha256", required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    view = commands.add_parser("view")
    view.add_argument("phase", choices=PHASES)
    view.add_argument("--start", type=int, default=1)
    view.add_argument("--count", type=int, default=50)
    commands.add_parser("seal").add_argument("phase", choices=PHASES)
    for action in ("inventory", "score", "verify"):
        commands.add_parser(action).set_defaults(phase="score")
    args = parser.parse_args()
    data, binding, previous, baseline, reference = release(args.branch, args.sha256)
    novel, carried = prior.partition(data, previous)
    binding, locked = joined(binding, novel, args.phase)
    if args.phase in PHASES:
        rows = mask(novel, args.phase)
        if args.action == "seal":
            codes = read_codes(sys.stdin.read())
            unmask(rows, args.phase, codes)
            save(args.phase, original.ballot(binding, args.phase, rows, codes))
            return
        require(1 <= args.start <= max(len(rows), 1) and args.count > 0, "Invalid range")
        print(canonical({"phase": args.phase, "count": len(rows), "mask": fingerprint(rows)}))
        for i, row in enumerate(display(rows), 1):
            if args.start <= i < args.start + args.count:
                print(canonical(row))
        return
    grades, agreement = combine(novel, carried, locked)
    inventory = {
        "binding": dict(binding),
        "agreement": agreement,
        "distinct_prior": len(carried),
        "distinct_new": len(novel),
        **prior.failures(grades),
    }
    if args.action == "inventory":
        save("inventory", inventory)
        return
    raw = original.committed(export.DIRECTORY / "inventory.json")
    require(parse(raw) == inventory, "Changed blind inventory")
    binding["inventory"] = sha(raw)
    reviewed = {fingerprint(key) for key in carried}
    result = {"binding": binding, **score(data, grades, reviewed, baseline, reference)}
    if args.action == "verify":
        raw = original.committed(export.DIRECTORY / "score.json")
        require(parse(raw) == result, "Changed semantic results")
        print(canonical({"verified": sha(raw)}))
    else:
        save("score", result)


if __name__ == "__main__":
    try:
        main()
    except AuditError as error:
        sys.exit(str(error))
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError, IndexError):
        sys.exit("Input unavailable, malformed, uncommitted or destination already sealed")
