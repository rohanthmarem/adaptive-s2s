import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from scripts.policy_reply_mask import (
    DIRECTORY,
    PHASES,
    PLAN_PATH,
    PROTOCOL,
    AuditError,
    canonical,
    display,
    fingerprint,
    mask,
    parse,
    read_codes,
    require,
    sha,
    validate_codes,
    validate_export,
)
from scripts.policy_reply_score import score

SOURCES = (
    DIRECTORY / "protocol.json",
    Path("scripts/policy_reply_mask.py"),
    Path("scripts/policy_reply_score.py"),
    Path("scripts/policy_reply_audit.py"),
)
EXPORT = Path(PROTOCOL["release"]["input"])


def git(*args):
    return subprocess.check_output(
        ["git", *args], stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )


def committed(path):
    raw = git("show", f"HEAD:{path}")
    require(raw == path.read_bytes(), "Uncommitted or changed input")
    return raw


def upstream():
    require(
        git("rev-parse", f"HEAD:{PLAN_PATH}").decode().strip() == PROTOCOL["registration"],
        "Unregistered study",
    )
    plan_sha = sha(committed(PLAN_PATH))
    digests = {}
    for key in ("mechanism", "capacity", "test"):
        suffix = "test" if key == "test" else f"{key}_predictions"
        raw = committed(PLAN_PATH.with_name(f"reply_{suffix}.json"))
        record = parse(raw)
        require(record["design"] == plan_sha, "Changed upstream design")
        if key == "test":
            require(record["locks"] == digests, "Registered score has different predictions")
        digests[key] = sha(raw)
    return digests


def release(export_sha):
    require(re.fullmatch(r"[0-9a-f]{64}", export_sha), "Parent SHA256 required")
    sources = {str(path): sha(committed(path)) for path in SOURCES}
    locks = upstream()
    raw = EXPORT.read_bytes()
    require(sha(raw) == export_sha, "Unreleased or changed public export")
    data = parse(raw)
    validate_export(data, locks)
    return data, {"export": export_sha, "sources": sources, "locks": locks}


def ballot(binding, phase, rows, codes):
    validate_codes(rows, phase, codes)
    return {
        "binding": dict(binding),
        "phase": phase,
        "mask_sha256": fingerprint(rows),
        "count": len(rows),
        "codes": codes,
    }


def joined(data, binding, phase):
    locked = {}
    binding = dict(binding)
    for previous in PHASES:
        if previous == phase:
            break
        raw = committed(DIRECTORY / f"{previous}.json")
        receipt = parse(raw)
        rows = mask(data, previous)
        require(
            receipt == ballot(binding, previous, rows, receipt["codes"]),
            "Grade receipt or mask mismatch",
        )
        binding[previous] = sha(raw)
        locked[previous] = receipt["codes"]
    return binding, locked


def save(name, value):
    path = DIRECTORY / f"{name}.json"
    raw = (json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
    print(canonical({"receipt": str(path), "sha256": sha(raw)}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sha256", required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    view = commands.add_parser("view")
    view.add_argument("phase", choices=PHASES)
    view.add_argument("--start", type=int, default=1)
    view.add_argument("--count", type=int, default=100)
    commands.add_parser("seal").add_argument("phase", choices=PHASES)
    commands.add_parser("score").set_defaults(phase="score")
    commands.add_parser("verify").set_defaults(phase="score")
    args = parser.parse_args()
    data, binding = release(args.sha256)
    if args.phase in PHASES:
        del data["train"]
    binding, locked = joined(data, binding, args.phase)
    if args.phase in PHASES:
        rows = mask(data, args.phase)
        if args.action == "seal":
            save(args.phase, ballot(binding, args.phase, rows, read_codes(sys.stdin.read())))
        else:
            require(1 <= args.start <= max(1, len(rows)) and args.count > 0, "Invalid range")
            print(canonical({"phase": args.phase, "count": len(rows), "mask": fingerprint(rows)}))
            for i, item in enumerate(display(rows), 1):
                if args.start <= i < args.start + args.count:
                    print(canonical(item))
        return
    result = {"binding": binding, **score(data, locked)}
    if args.action == "verify":
        raw = committed(DIRECTORY / "score.json")
        require(parse(raw) == result, "Score mismatch")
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
