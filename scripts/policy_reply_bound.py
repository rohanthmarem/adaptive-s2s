import argparse
import subprocess
import sys
from pathlib import Path

from scripts import policy_reply_audit as original
from scripts import policy_reply_small as previous
from scripts.policy_reply_mask import (
    PHASES,
    AuditError,
    canonical,
    display,
    fingerprint,
    parse,
    read_codes,
    require,
    sha,
)
from scripts.policy_reply_small import digest, encoded

DIRECTORY = Path("experiments/policy/reply_bound")
REGISTRATION = DIRECTORY / "protocol.json"
PROTOCOL_BLOB = "4130881de58b5d822a7ffcaeffa21cd2562986b5"
RULES = parse(REGISTRATION.read_bytes())
SCHEMA = RULES["schema"]
ANALYSIS = RULES["analysis"]
ARMS = tuple(RULES["generation"]["arms"])
ROOT = Path(RULES["release"]["directory"])
SOURCES = (
    REGISTRATION,
    Path("scripts/policy_reply_bound.py"),
    Path("scripts/policy_reply_bound_export.py"),
    Path("scripts/policy_reply_bound_metrics.py"),
    Path("tests/test_policy_reply_bound.py"),
)


def sources():
    bindings = RULES["bindings"] | {str(REGISTRATION): PROTOCOL_BLOB}
    tree = original.git("ls-tree", "HEAD", "--", *bindings).decode()
    blobs = {path: info.split()[2] for info, path in (line.split("\t") for line in tree.splitlines())}
    require(blobs == bindings, "Changed registered study or predecessor")
    public = [p for p in bindings if p.endswith((".py", "/protocol.json", "/reply_plan.json"))]
    hashes = original.git("hash-object", "--no-filters", "--", *public).decode().splitlines()
    require(
        hashes == [bindings[p] for p in public]
        and RULES["review"]["repeats"] == previous.RULES["review"]["repeats"]
        and RULES["release"]["visible"] == previous.RULES["release"]["visible"]
        and ANALYSIS["panels"] == previous.RULES["analysis"]["panels"],
        "Changed public study dependency",
    )
    return {str(p): sha(original.committed(p)) for p in SOURCES}


def commitment(reveal_sha):
    require(digest(reveal_sha), "Invalid release")
    return fingerprint([SCHEMA, "reveal", reveal_sha])


def read(name, expected):
    require(name in RULES["release"]["files"] and digest(expected), "Missing release")
    raw = (ROOT / f"{name}.json").read_bytes()
    require(sha(raw) == expected, "Changed or unreleased packet")
    payload = parse(raw)
    require(encoded(payload) == raw, "Packet encoding changed")
    return payload


def receipt(released):
    packet = read("receipt", released)
    require(
        set(packet) == {"schema", "sources", "commitment", "novel", "files"}
        and packet["schema"] == SCHEMA and packet["sources"] == sources()
        and digest(packet["commitment"]) and set(packet["files"]) == {*PHASES, "carried"}
        and all(map(digest, packet["files"].values()))
        and type(packet["novel"]) is int and 0 <= packet["novel"] <= ANALYSIS["logical_outputs"],
        "Unexpected receipt, mask, or evaluator",
    )
    return packet


def joined(released, stage):
    require(stage in (*PHASES, "inventory", "score", "verify"), "Unknown phase")
    packet = receipt(released)
    binding = {"schema": SCHEMA, "receipt": released}
    first, agreement = {}, {}
    for phase in PHASES:
        rows = previous.rows_for(read(phase, packet["files"][phase]), phase, packet["novel"])
        if first:
            require(set(rows.values()) == first["content"].keys(), "Mismatched review pool")
        if phase == stage:
            return packet, binding, rows, None
        raw = original.committed(DIRECTORY / f"{phase}.json")
        codes = parse(raw)["codes"]
        require(encoded(original.ballot(binding, phase, rows, codes)) == raw, "Unbound grade")
        first[phase], agreement[phase] = previous.checked_codes(rows, phase, codes)
        binding[phase] = sha(raw)
    past = read("carried", packet["files"]["carried"])
    fresh = {key: (move, first["affect"][key]) for key, move in first["content"].items()}
    inventory = {
        "binding": dict(binding),
        "agreement": agreement,
        "distinct_prior": len(past),
        "distinct_new": len(fresh),
        **previous.diagnostic(past, fresh),
    }
    if stage == "inventory":
        return packet, binding, inventory, None
    raw = original.committed(DIRECTORY / "inventory.json")
    require(raw == encoded(inventory), "Unbound blind inventory")
    binding["inventory"] = sha(raw)
    return packet, binding, fresh, past


def save(name, value):
    path = DIRECTORY / f"{name}.json"
    raw = encoded(value)
    with path.open("xb") as stream:
        stream.write(raw)
    print(canonical({"receipt": str(path), "sha256": sha(raw)}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt-sha", required=True)
    actions = parser.add_subparsers(dest="action", required=True)
    view = actions.add_parser("view")
    view.add_argument("phase", choices=PHASES)
    view.add_argument("--start", type=int, default=1)
    view.add_argument("--count", type=int, default=50)
    actions.add_parser("seal").add_argument("phase", choices=PHASES)
    actions.add_parser("inventory")
    args = parser.parse_args()
    phase = getattr(args, "phase", args.action)
    _, binding, rows, _ = joined(args.receipt_sha, phase)
    if args.action == "view":
        require(1 <= args.start <= max(1, len(rows)) and args.count > 0, "Bad display range")
        print(canonical({"phase": phase, "count": len(rows)}))
        for i, entry in enumerate(display(rows), 1):
            if args.start <= i < args.start + args.count:
                print(canonical(entry))
    elif args.action == "seal":
        codes = read_codes(sys.stdin.read())
        require(list(rows) == list(codes), "Missing or reordered grades")
        previous.checked_codes(rows, phase, codes)
        save(phase, original.ballot(binding, phase, rows, codes))
    else:
        save(phase, rows)


if __name__ == "__main__":
    try:
        main()
    except AuditError as error:
        sys.exit(str(error))
    except (OSError, ValueError, IndexError, KeyError, TypeError, subprocess.CalledProcessError):
        sys.exit("Changed packet, incomplete review, uncommitted stage or existing lock")
