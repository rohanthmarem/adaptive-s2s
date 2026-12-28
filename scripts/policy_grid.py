import argparse
import json
import subprocess
import sys

from scripts import policy_delivery as ballot
from scripts import policy_grid_common as grid
from scripts.policy_grid_score import score
from scripts.policy_reply_mask import AuditError, canonical, parse, read_codes, require, sha


def review(args, novel, path, stamp, rows):
    raw = path.read_bytes() if path.exists() else b""
    if args.action == "record":
        raw = ballot.submit(path, raw, stamp, rows, read_codes(sys.stdin.read()))
    count = len(ballot.restore(raw, stamp, rows)) if raw else 0
    print(canonical({
        "phase": args.phase, "recorded": count, "displays": len(rows),
        "mask_sha256": stamp["mask_sha256"], "receipt_sha256": sha(raw) if raw else None,
        "complete": bool(raw) and count == len(rows),
    }))
    if args.action == "view":
        start = args.start if args.start is not None else count + 1
        require(1 <= start <= len(rows) + 1 and args.count > 0, "Invalid display range")
        for i, (ident, key) in enumerate(rows.items(), 1):
            if start <= i < start + args.count:
                print(json.dumps(
                    grid.prior.display(args.phase, ident, novel[key]), separators=(",", ":")
                ))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sha256", required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    view = commands.add_parser("view")
    view.add_argument("phase", choices=grid.PHASES)
    view.add_argument("--start", type=int)
    view.add_argument("--count", type=int, default=32)
    for action in ("record", "status"):
        commands.add_parser(action).add_argument("phase", choices=grid.PHASES)
    for action in ("score", "verify"):
        commands.add_parser(action).set_defaults(phase="score")
    args = parser.parse_args()
    binding = grid.release(args.sha256)
    novel = grid.read_file(binding, "novel")
    grades, agreement = {}, {}
    for phase in grid.PHASES:
        rows = grid.mask(novel, phase)
        stamp = ballot.header(binding, phase, rows)
        path = grid.DIRECTORY / f"{phase}.jsonl"
        if args.phase == phase:
            review(args, novel, path, stamp, rows)
            return
        raw = grid.committed(path)
        codes = ballot.restore(raw, stamp, rows)
        require(len(codes) == len(rows), "Unfinished ballot")
        binding[phase] = sha(raw)
        if args.phase == "score":
            grades[phase], agreement[phase] = grid.unmask(rows, phase, codes)
    old, link = grid.archive()
    receipt = grid.ledger_binding(binding["pool_grid"])
    items = {"novel": novel, "linkage": grid.read_file(binding, "linkage")}
    result = {
        "binding": binding, "ballots": agreement, **score(items, old, link, receipt, grades)
    }
    destination = grid.DIRECTORY / "score.json"
    if args.action == "verify":
        raw = grid.committed(destination)
        require(parse(raw) == result, "Changed grid score")
        print(canonical({"verified": sha(raw)}))
    else:
        raw = grid.prior.encode(result)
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
