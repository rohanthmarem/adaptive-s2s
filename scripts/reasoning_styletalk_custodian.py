from __future__ import annotations

import argparse
import json
import os
import stat
import sys

from scripts.reasoning_direct_store import digest, file_hash, read, require, sha
from scripts.reasoning_styletalk import SOURCE, safe_open
from scripts.reasoning_styletalk_release import SEAL, census, git_blob, parse_rows, plan, training_bytes


def verify_blob(data, expected):
    require(len(data) == expected["bytes"], "wrong_size")
    require(git_blob(data) == expected["git_blob"], "wrong_blob")


def authorize(receipt, pin):
    require(receipt["plan_sha256"] == pin, "wrong_plan")
    require(receipt["guard"]["ok"] and receipt["training"]["usable"], "training_not_usable")
    require(receipt["guard"]["schema"] == digest(receipt["training"]), "unsealed_training")


def count_only(train, held, config):
    verify_blob(held, config["custodian"]["source"])
    prior, _ = parse_rows(train)
    groups, _ = parse_rows(held)
    inventory = census(groups, prior)
    pairs = inventory["arity"]["2"]
    return {
        "csv_sha256": sha(held),
        "counts": inventory,
        "denominator": pairs["groups"],
        "passes_metadata_floor": pairs["clean_effective_n"] >= config["decision"]["min_effective_n"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count-only", action="store_true", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--train-seal", required=True)
    args = parser.parse_args()
    try:
        config = plan(args.plan)
        require(file_hash(SEAL) == args.train_seal, "train_seal")
        authorize(read(SEAL), args.plan)
        train = training_bytes(config)
        path = SOURCE / "eval.csv"
        require(path.resolve(strict=True) == path, "link")
        size = config["custodian"]["source"]["bytes"]
        with open(path, "rb", opener=safe_open) as handle:
            info = os.fstat(handle.fileno())
            require(stat.S_ISREG(info.st_mode) and info.st_size == size, "file")
            result = count_only(train, handle.read(size), config)
        result.update(plan=args.plan, train_seal=args.train_seal)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
