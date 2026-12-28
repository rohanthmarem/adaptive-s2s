import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np

from scripts import v6_listener_mix_transfer as held

LOCK = held.INPUTS.with_name("listener_mix_overlap.json")
FAILURE = Path("out/encoder_v6/mfExtractA.log")


def report(rows, known):
    if not rows:
        raise ValueError("No inputs")
    counts = Counter(key for _, key, _ in rows)
    groups = defaultdict(set)
    sources = {}
    for lang, key, full in rows:
        groups[key].add(full)
        stats = sources.setdefault(
            lang, {"rows": 0, "training_matches": 0, "within_or_across_held": 0, "excluded": 0}
        )
        stats["rows"] += 1
        stats["training_matches"] += key in known
        stats["within_or_across_held"] += counts[key] > 1
        stats["excluded"] += key in known or counts[key] > 1
    repeated = [key for key, n in counts.items() if n > 1]
    return {
        **sources,
        "stop": any(v["excluded"] for v in sources.values()),
        "duplicate_groups": len(repeated),
        "identical_float_groups": sum(len(groups[k]) == 1 for k in repeated),
    }


def features(language, raw):
    hashes = held.held_hashes(raw)
    frames = raw["frames"]
    edges = held.dev.check_layout(frames, raw["ticks"])
    return [
        (language, key, hashlib.sha256(frames[i:j].tobytes()).hexdigest())
        for key, (i, j) in zip(hashes, pairwise(edges), strict=True)
    ]


def audit():
    held.require_seals()
    if b"ValueError: Repeated evaluation features" not in FAILURE.read_bytes():
        raise ValueError("Missing original refusal")
    code = held.dependencies()
    archives = {a: held.archive_sha(a, held.archive_path(a)) for a in held.ORDER}
    index = json.loads(held.INDEX.read_bytes())
    index_sha = held.digest(held.INDEX)
    known = held.training_keys()
    seen = set(known)
    rows = []
    blocks = []
    for language, file, entries in held.slices(index):
        path = held.ROOT / file
        if not held.cached(
            path, {"code": code, "archives": archives, "index": index_sha, "file": file}
        ):
            raise ValueError("Refusal not reproduced from sealed features")
        with np.load(path, allow_pickle=False) as payload:
            block = {
                "language": language,
                "file": file,
                "n": len(entries),
                "ticks": int(payload["ticks"].sum()),
                "sha": held.digest(path),
            }
        items = features(language, held.bank(block))
        rows.extend(items)
        blocks.append(block)
        try:
            held.reject_overlaps(seen, [item[1] for item in items])
        except ValueError as exc:
            if str(exc) != "Repeated evaluation features":
                raise
            break
    result = report(rows, known)
    if not result["stop"] or code != held.dependencies():
        raise ValueError("Refusal not reproduced")
    return {
        "refused": True,
        "primary_eligible": False,
        "before_predictions": True,
        "before_ratings": True,
        "through_first_failed_block": result,
        "blocks": blocks,
        "original_log": held.digest(FAILURE),
        "archives": archives,
        "index": index_sha,
        "code": code,
        "audit": held.digest(Path(__file__)),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if not args.verify and any(
        p.exists() for p in (held.INPUTS, held.PREDICTIONS, held.AUDIT, held.RESULT, LOCK)
    ):
        raise ValueError("Initial evaluation already recorded")
    result = audit()
    if args.verify:
        if held.committed(LOCK) != result:
            raise ValueError("Changed refusal")
    else:
        held.write_once(LOCK, result)
    print(result["through_first_failed_block"])
