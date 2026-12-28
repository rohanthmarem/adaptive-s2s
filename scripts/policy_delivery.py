import argparse
import fcntl
import json
import os
import subprocess
import sys

from scripts import policy_delivery_common as study
from scripts.policy_delivery_score import score
from scripts.policy_reply_mask import (
    AuditError, canonical, fingerprint, parse, read_codes, require, sha,
)


def path(phase):
    return study.DIRECTORY / f"{phase}.jsonl"


def header(binding, phase, rows):
    return {
        "binding": dict(binding),
        "phase": phase,
        "displays": len(rows),
        "mask_sha256": fingerprint(rows),
    }


def restore(raw, stamp, rows):
    lines = raw.splitlines()
    require(
        lines and raw.endswith(b"\n") and parse(lines[0]) == stamp,
        "Incomplete or changed ballot header",
    )
    ids = list(rows)
    codes = {}
    for line in lines[1:]:
        entry = parse(line)
        require(
            set(entry) == {"start", "codes"}
            and type(entry["start"]) is int
            and entry["start"] == len(codes) + 1
            and isinstance(entry["codes"], list)
            and entry["codes"]
            and len(codes) + len(entry["codes"]) <= len(rows),
            "Missing, duplicate or excessive grades",
        )
        for code in entry["codes"]:
            require(study.valid_code(stamp["phase"], code), "Invalid ballot code")
            codes[ids[len(codes)]] = code
    return codes


def extend(raw, stamp, rows, new):
    current = restore(raw, stamp, rows) if raw else {}
    offset = len(current)
    require(
        list(new) == list(rows)[offset : offset + len(new)]
        and (new or (not raw and not rows)),
        "Expected next ungraded consecutive IDs",
    )
    result = raw or study.encode(stamp)
    if new:
        result += study.encode({"start": offset + 1, "codes": list(new.values())})
    require(restore(result, stamp, rows) == current | new, "Grade serialization changed")
    return result


def submit(destination, raw, stamp, rows, new):
    result = extend(raw, stamp, rows, new)
    with destination.open("a+b") as out:
        fcntl.flock(out.fileno(), fcntl.LOCK_EX)
        out.seek(0)
        require(out.read() == raw, "Ballot already advanced")
        out.write(result[len(raw) :])
        out.flush()
        os.fsync(out.fileno())
    return result


def prior(items, binding, phase):
    binding = dict(binding)
    grades, agreement = {}, {}
    for name in study.PHASES:
        if name == phase:
            break
        rows = study.mask(items, name)
        raw = study.committed(path(name))
        codes = restore(raw, header(binding, name, rows), rows)
        require(len(codes) == len(rows), "Prior ballot is incomplete")
        if phase == "score":
            grades[name], agreement[name] = study.unmask(rows, name, codes)
        binding[name] = sha(raw)
        if name == "wording":
            items["replies"] = study.read_replies(binding)
    return binding, grades, agreement


def review(args, items, binding):
    phase = args.phase
    rows = study.mask(items, phase)
    stamp = header(binding, phase, rows)
    destination = path(phase)
    raw = destination.read_bytes() if destination.exists() else b""
    if args.action == "record":
        raw = submit(destination, raw, stamp, rows, read_codes(sys.stdin.read()))
    count = len(restore(raw, stamp, rows)) if raw else 0
    print(canonical({
        "phase": phase,
        "recorded": count,
        "displays": len(rows),
        "mask_sha256": stamp["mask_sha256"],
        "receipt_sha256": sha(raw) if raw else None,
        "complete": bool(raw) and count == len(rows),
    }))
    if args.action == "view":
        start = args.start if args.start is not None else count + 1
        require(1 <= start <= len(rows) + 1 and args.count > 0, "Invalid range")
        for i, (ident, key) in enumerate(rows.items(), 1):
            if start <= i < start + args.count:
                print(json.dumps(study.display(phase, ident, key), separators=(",", ":")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sha256", required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    view = commands.add_parser("view")
    view.add_argument("phase", choices=study.PHASES)
    view.add_argument("--start", type=int)
    view.add_argument("--count", type=int, default=32)
    for name in ("record", "status"):
        commands.add_parser(name).add_argument("phase", choices=study.PHASES)
    for name in ("score", "verify"):
        commands.add_parser(name).set_defaults(phase="score")
    args = parser.parse_args()
    items, binding = study.read_release(args.sha256)
    binding, grades, agreement = prior(items, binding, args.phase)
    if args.phase in study.PHASES:
        review(args, items, binding)
        return
    items["linkage"] = study.read_linkage(binding)
    result = {"binding": binding, "ballots": agreement, **score(items, grades)}
    destination = study.DIRECTORY / "score.json"
    if args.action == "verify":
        raw = study.committed(destination)
        require(parse(raw) == result, "Changed semantic audit")
        print(canonical({"verified": sha(raw)}))
    else:
        raw = (json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
        with destination.open("xb") as out:
            out.write(raw)
        print(canonical({"receipt": str(destination), "sha256": sha(raw)}))


if __name__ == "__main__":
    try:
        main()
    except AuditError as exc:
        sys.exit(str(exc))
    except (OSError, subprocess.CalledProcessError, KeyError, TypeError, ValueError, IndexError):
        sys.exit("Input unavailable, malformed, uncommitted or destination already sealed")
