from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

PROTOCOL = Path("experiments/policy/requests/protocol.json")
PROTOCOL_SHA256 = "36a3914706796a5760d3567678ddc9f98d6a0e4aeaae4c26a2b90f9e13b148f1"


def require(value, reason):
    if not value:
        raise ValueError(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def unique_object(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Repeated JSON field")
    return result


def read_locked(path, expected):
    raw = path.read_bytes()
    require(digest(raw) == expected, "Input digest mismatch")
    return json.loads(raw, object_pairs_hook=unique_object)


RULES = read_locked(PROTOCOL, PROTOCOL_SHA256)
VISIBLE = RULES["mask"]["visible"]
FIELDS = RULES["fields"]
SCALES = [RULES["scale"].get(k, RULES["scale"]["flag"]) for k in FIELDS]
INVALID = "!" * len(FIELDS)


def visible(row):
    return {k: row[k] for k in VISIBLE}


def validate(rows):
    require(type(rows) is list and len(rows) == RULES["n"], "Unexpected panel size")
    for row in rows:
        require(type(row) is dict and set(row) == {"id", *VISIBLE}, "Unexpected item fields")
        require(
            type(row["id"]) is int or isinstance(row["id"], str) and row["id"].strip(),
            "Invalid join identifier",
        )
        require(
            all(isinstance(row[k], str) and row[k].strip() for k in ("facts", "user"))
            and (row["reply"] is None or isinstance(row["reply"], str)),
            "Malformed display",
        )
    require(len({row["id"] for row in rows}) == len(rows), "Duplicate join identifier")
    require(len({canonical(visible(r)) for r in rows}) == len(rows), "Duplicate display")


def rank(purpose, value):
    return digest(canonical([RULES["salt"], purpose, value]))


def schedule(rows):
    validate(rows)
    count = RULES["repeats"]
    half = (len(rows) + count) // 2
    repeated = sorted(rows, key=lambda r: rank("repeat", visible(r)))[:count]
    offsets = sorted(range(half), key=lambda i: rank("slot", i))[:count]
    positions = {}
    for pos, row in zip(offsets, repeated, strict=True):
        positions[pos] = positions[pos + half] = row
    reserved = {r["id"] for r in repeated}
    remaining = (r for r in rows if r["id"] not in reserved)
    ordered = iter(sorted(remaining, key=lambda r: rank("order", visible(r))))
    result = [positions[i] if i in positions else next(ordered) for i in range(half * 2)]
    require(next(ordered, None) is None and len(result) == len(rows) + count, "Incomplete schedule")
    return result


def binding(displays):
    return {
        "source": RULES["sha256"],
        "protocol": PROTOCOL_SHA256,
        "displays": digest(canonical([visible(r) for r in displays])),
    }


def decode(code, reply):
    require(isinstance(code, str) and len(code) == len(FIELDS), "Wrong rating length")
    require("!" not in code or code == INVALID, "Partially invalid rating")
    require((reply or "").strip() or code == INVALID, "Missing reply must be invalid")
    require(all(c in s for c, s in zip(code, SCALES, strict=True)), "Unknown rating")
    return {
        field: scale[c] for field, c, scale in zip(FIELDS, code, SCALES, strict=True)
    }


def frequencies(rows, fields):
    return {field: dict(Counter(row[field] for row in rows)) for field in fields}


def ballot(rows, displays, codes):
    require(len(displays) == len(codes), "Wrong number of ratings")
    first, transitions, exact = {}, [], 0
    for row, code in zip(displays, codes, strict=True):
        rating = decode(code, row["reply"])
        if row["id"] not in first:
            first[row["id"]] = rating
            continue
        original = first[row["id"]]
        exact += original == rating
        transitions.append({k: original[k] + ">" + rating[k] for k in FIELDS})
    require(len(first) == RULES["n"], "Missing first judgment")
    require(len(transitions) == RULES["repeats"], "Missing repeat judgment")
    judged = [{"id": r["id"], **first[r["id"]]} for r in rows]
    header = {"schema": RULES["schema"], "binding": binding(displays)}
    private = {**header, "judgments": judged, "codes": codes}
    agreement = {
        "repeated": len(transitions),
        "exact": exact,
        "transitions": frequencies(transitions, FIELDS),
    }
    raw = canonical(private) + b"\n"
    public = {
        **header,
        "ballot_sha256": digest(raw),
        "n": len(judged),
        "displays": len(displays),
        "counts": frequencies(judged, FIELDS),
        "agreement": agreement,
    }
    return raw, public


def write_once(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as output:
        output.write(raw)
        output.flush()
        os.fsync(output.fileno())
    require(path.read_bytes() == raw, "Receipt verification failed")


def run(operation, source_sha256, display_sha256):
    require(source_sha256 == RULES["sha256"], "Source is not registered")
    rows = read_locked(Path(RULES["file"]), source_sha256)
    displays = schedule(rows)
    locked = binding(displays)
    if operation == "ingest":
        print(json.dumps(locked))
        return
    require(display_sha256 == locked["displays"], "Display order changed")
    if operation == "view":
        for row in displays:
            print(json.dumps(visible(row)))
        return
    require(operation == "seal", "Unexpected operation")
    private, public = ballot(rows, displays, sys.stdin.read().split())
    destination = RULES["destination"]
    target = Path(destination["public"])
    require(not target.exists(), "Public lock exists")
    write_once(Path(destination["private"]), private)
    write_once(target, (json.dumps(public, sort_keys=True, indent=2) + "\n").encode())
    print(json.dumps(public, sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["ingest", "view", "seal"])
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--display-sha256")
    args = parser.parse_args()
    run(args.operation, args.sha256, args.display_sha256)


if __name__ == "__main__":
    main()
