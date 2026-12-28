import argparse
import subprocess
import sys

from scripts import policy_delivery as ballot
from scripts import policy_guidance_common as study
from scripts.policy_grid import review
from scripts.policy_guidance_score import score
from scripts.policy_reply_mask import AuditError, canonical, parse, require, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sha256", required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    view = commands.add_parser("view")
    view.add_argument("phase", choices=study.PHASES)
    view.add_argument("--start", type=int)
    view.add_argument("--count", type=int, default=32)
    for action in ("record", "status"):
        commands.add_parser(action).add_argument("phase", choices=study.PHASES)
    for action in ("score", "verify"):
        commands.add_parser(action).set_defaults(phase="score")
    args = parser.parse_args()
    binding = study.release(args.sha256)
    novel = study.read_file(binding, "novel")
    grades, agreement = {}, {}
    for phase in study.PHASES:
        rows = study.mask(novel, phase)
        stamp = ballot.header(binding, phase, rows)
        path = study.DIRECTORY / f"{phase}.jsonl"
        if args.phase == phase:
            review(args, novel, path, stamp, rows)
            return
        raw = study.committed(path)
        codes = ballot.restore(raw, stamp, rows)
        require(len(codes) == len(rows), "Unfinished ballot")
        binding[phase] = sha(raw)
        if args.phase == "score":
            grades[phase], agreement[phase] = study.unmask(rows, phase, codes)
    receipt, test = study.ledger_binding(*(binding[name] for name in study.RECEIPTS))
    old = study.archive(receipt)
    items = {"novel": novel, "linkage": study.read_file(binding, "linkage")}
    result = {
        "binding": binding, "ballots": agreement, **score(items, old, receipt, test, grades)
    }
    destination = study.DIRECTORY / "score.json"
    if args.action == "verify":
        raw = study.committed(destination)
        require(parse(raw) == result, "Changed guidance score")
        print(canonical({"verified": sha(raw)}))
    else:
        raw = study.prior.encode(result)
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
