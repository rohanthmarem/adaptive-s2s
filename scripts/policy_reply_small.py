import argparse
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

from scripts import policy_reply_audit as original
from scripts import policy_reply_lora as large
from scripts import policy_reply_scale as prior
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
    valid_history,
    validate_codes,
)

DIRECTORY = Path("experiments/policy/reply_small")
REGISTRATION = DIRECTORY / "protocol.json"
PROTOCOL_BLOB = "80aaa1ac30b9c19882e63bf550eaec72b627b254"
RULES = parse(REGISTRATION.read_bytes())
SCHEMA = RULES["schema"]
ROOT = Path(RULES["release"]["directory"])
SOURCES = (REGISTRATION,) + tuple(
    Path(f"scripts/policy_reply_small{suffix}.py")
    for suffix in ("", "_export", "_metrics", "_tests")
)
PACKETS = (*PHASES, "carried")


def encoded(data):
    return (canonical(data) + "\n").encode()


def digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def sources():
    blob = original.git("rev-parse", f"HEAD:{REGISTRATION}").decode().strip()
    require(blob == PROTOCOL_BLOB, "Unregistered protocol")
    return {str(path): sha(original.committed(path)) for path in SOURCES}


def mask(novel, phase, nonce):
    require(phase in PHASES and digest(nonce), "Invalid mask request")
    require(len(set(novel)) == len(novel), "Duplicate review tuple")
    require(RULES["review"]["repeats"] == large.RULES["review"]["repeats"], "Repeat drift")

    def rank(purpose, key):
        return fingerprint([SCHEMA, nonce, phase, purpose, key])

    keys = sorted(novel, key=lambda k: rank("order", k))
    count = RULES["review"]["repeats"]
    repeated = set(sorted(keys, key=lambda k: rank("repeat", k))[:count])
    sequence = []
    for i, key in enumerate(keys):
        sequence.append(key)
        other = keys[(i + len(keys) // 2) % len(keys)]
        if other in repeated:
            sequence.append(other)
    rng = random.Random(rank("id", len(sequence)))
    ids = rng.sample(range(10000, 100000), len(sequence))
    return {phase[0].upper() + str(i): key for i, key in zip(ids, sequence, strict=True)}


def rows_for(packet, phase, n):
    require(phase in PHASES and isinstance(packet, list), "Unexpected ballot")
    rows = {}
    for row in packet:
        require(set(row) == set(RULES["release"]["visible"]), "Metadata in masked display")
        ident = row["id"]
        require(
            re.fullmatch(phase[0].upper() + "[0-9]{5}", ident) and ident not in rows
            and valid_history(row["history"]) and isinstance(row["script_text"], str)
            and row["script_text"].strip() and isinstance(row["reply"], str)
            and not screened(row["reply"]),
            "Invalid display",
        )
        rows[ident] = display_key(row, row["reply"])
    counts = Counter(rows.values())
    require(
        len(counts) == n and max(counts.values(), default=0) <= 2
        and len(rows) == n + min(n, RULES["review"]["repeats"]),
        "Wrong number of masked displays",
    )
    return rows


def anonymous(key, codes):
    return [fingerprint(key), fingerprint(key[:2]), *codes]


def diagnostic(previous, grades):
    require(isinstance(previous, list), "Invalid carried list")
    keys, identities = {}, set()
    for entry in [*previous, *(anonymous(k, v) for k, v in grades.items())]:
        require(isinstance(entry, list) and len(entry) == 4, "Invalid prior record")
        ident, context, move, fits = entry
        require(
            digest(ident) and digest(context) and ident not in identities,
            "Duplicate or unbound prior rating",
        )
        identities.add(ident)
        for phase, code in zip(PHASES, (move, fits), strict=True):
            validate_codes({ident: None}, phase, {ident: code})
        keys[context, "", ident] = (move, fits)
    result = prior.failures(keys)
    for entry in result["categories"].values():
        del entry["keys"]
    return result


def commitment(reveal_sha):
    require(digest(reveal_sha), "Invalid release digest")
    return fingerprint([SCHEMA, "reveal", reveal_sha])


def packets(reveal, novel, carried, pinned):
    data = {
        phase: list(display(mask(novel, phase, reveal["nonce"])))
        for phase in PHASES
    }
    data["carried"] = sorted(anonymous(k, v) for k, v in carried.items())
    receipt = {
        "schema": SCHEMA,
        "sources": pinned,
        "commitment": commitment(sha(encoded(reveal))),
        "novel": len(novel),
        "files": {k: sha(encoded(v)) for k, v in data.items()},
    }
    return {**data, "receipt": receipt, "reveal": reveal}


def verified_file(name, expected):
    require(digest(expected), "File release required")
    raw = (ROOT / f"{name}.json").read_bytes()
    require(sha(raw) == expected, "Missing authorization or altered file")
    value = parse(raw)
    require(encoded(value) == raw, "Noncanonical projection")
    return value


def receipt(released):
    data = verified_file("receipt", released)
    require(
        set(data) == {"schema", "sources", "commitment", "novel", "files"}
        and data["schema"] == SCHEMA and data["sources"] == sources()
        and digest(data["commitment"]) and set(data["files"]) == set(PACKETS)
        and all(map(digest, data["files"].values()))
        and type(data["novel"]) is int and 0 <= data["novel"] <= 880,
        "Wrong receipt, source or release",
    )
    return data


def save(name, data):
    path = DIRECTORY / f"{name}.json"
    raw = encoded(data)
    with path.open("xb") as stream:
        stream.write(raw)
    print(canonical({"receipt": str(path), "sha256": sha(raw)}))


def checked_codes(rows, phase, codes):
    validate_codes(rows, phase, codes)
    return large.unmask(rows, phase, {ident: codes[ident] for ident in rows})


def joined(released, packet, phase):
    require(phase in (*PHASES, "inventory", "score", "verify"), "Unexpected stage")
    binding = {"receipt": released, "schema": SCHEMA}
    stages, agreement = {}, {}
    for name in PHASES:
        rows = rows_for(verified_file(name, packet["files"][name]), name, packet["novel"])
        if stages:
            require(set(rows.values()) == stages["content"].keys(), "Changed pool")
        if phase == name:
            return binding, rows, None
        raw = original.committed(DIRECTORY / f"{name}.json")
        saved = parse(raw)
        codes = saved["codes"]
        require(encoded(original.ballot(binding, name, rows, codes)) == raw, "Changed ballot")
        stages[name], agreement[name] = checked_codes(rows, name, codes)
        binding[name] = sha(raw)
    prior_codes = verified_file("carried", packet["files"]["carried"])
    grades = {k: (v, stages["affect"][k]) for k, v in stages["content"].items()}
    inventory = {
        "binding": dict(binding),
        "agreement": agreement,
        "distinct_prior": len(prior_codes),
        "distinct_new": len(grades),
        **diagnostic(prior_codes, grades),
    }
    if phase == "inventory":
        return binding, inventory, None
    raw = original.committed(DIRECTORY / "inventory.json")
    require(encoded(inventory) == raw, "Changed masked inventory")
    binding["inventory"] = sha(raw)
    return binding, grades, prior_codes


def after_seal(packet, reveal_sha, novel, prior_codes):
    from scripts import policy_reply_small_export as export
    from scripts import policy_reply_small_metrics as metrics

    require(commitment(reveal_sha) == packet["commitment"], "Unreleased reveal")
    reveal = verified_file("reveal", reveal_sha)
    data, old, provenance, baseline, locks = export.replay(reveal)
    expected, carried = prior.partition(data, old)
    rebuilt = packets(reveal, expected, carried, packet["sources"])
    require(
        packet == rebuilt["receipt"] and prior_codes == rebuilt["carried"]
        and set(expected) == set(novel),
        "Mask, carryover or reveal disagreement",
    )
    reuse = {key: provenance[key] for key in carried}
    return {
        "upstream": fingerprint(locks),
        "reveal": reveal_sha,
        **metrics.score(data, carried | novel, reuse, baseline),
    }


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
    for name in ("score", "verify"):
        actions.add_parser(name).add_argument("--reveal-sha", required=True)
    args = parser.parse_args()
    phase = getattr(args, "phase", args.action)
    packet = receipt(args.receipt_sha)
    binding, rows, prior_codes = joined(args.receipt_sha, packet, phase)
    if args.action == "view":
        require(1 <= args.start <= max(len(rows), 1) and args.count > 0, "Invalid display range")
        print(canonical({"phase": phase, "count": len(rows)}))
        for i, row in enumerate(display(rows), 1):
            if args.start <= i < args.start + args.count:
                print(canonical(row))
    elif args.action == "seal":
        codes = read_codes(sys.stdin.read())
        require(list(codes) == list(rows), "Missing or reordered IDs")
        checked_codes(rows, phase, codes)
        save(phase, original.ballot(binding, phase, rows, codes))
    elif args.action == "inventory":
        save(phase, rows)
    else:
        result = {"binding": binding, **after_seal(packet, args.reveal_sha, rows, prior_codes)}
        if args.action == "score":
            save("score", result)
        else:
            raw = original.committed(DIRECTORY / "score.json")
            require(raw == encoded(result), "Changed semantic estimates")
            print(canonical({"verified": sha(raw)}))


if __name__ == "__main__":
    try:
        main()
    except AuditError as error:
        sys.exit(str(error))
    except (OSError, ValueError, IndexError, KeyError, TypeError, subprocess.CalledProcessError):
        sys.exit("Invalid packet, uncommitted prerequisite or existing receipt")
