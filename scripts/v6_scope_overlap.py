import argparse
import hashlib
import json
from pathlib import Path

import torch

from scripts import v6_scope_source as source
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed
from scripts.v6_rav_ratings_data import committed as contract

PROTOCOL = source.PLAN.with_name("scope_overlap_plan.json")
NAMES = ("main", "repeat", "transfer")


def inventory(rows, coverage):
    if set(rows) != set(NAMES) or any(len(rows[k]) != coverage[k] for k in NAMES):
        raise ValueError("Unexpected cohort coverage")
    overlaps = []
    for field in range(3):
        indices = {name: {row[field]: i for i, row in enumerate(rows[name])} for name in NAMES}
        if any(len(indices[name]) != coverage[name] for name in NAMES):
            raise ValueError("Duplicate within a single cohort")
        distinct = set().union(*indices.values())
        if len(distinct) != coverage["total_distinct"]:
            raise ValueError("Duplicate inventory changed")
        for a, b in (("main", "repeat"), ("main", "transfer"), ("repeat", "transfer")):
            same = indices[a].keys() & indices[b].keys()
            if len(same) != coverage[f"{a}_{b}"]:
                raise ValueError("Unexpected cross-cohort recording")
            for k in sorted(same):
                left, right = indices[a][k], indices[b][k]
                if rows[a][left] != rows[b][right]:
                    raise ValueError("Content, audio or transcript mismatch")
                if field == 0:
                    overlaps.append((left, right))
    return sorted(overlaps)


def prepare(download):
    plan = contract(PROTOCOL)
    path = source.speech.HOME / "assets.json"
    if source.pin() != plan["base"] or digest(path) != plan["index"]:
        raise ValueError("Release or protocol changed")
    table = source.roster(path, False)
    proof = {
        "protocol": plan["base"],
        "index": plan["index"],
        "amendment": digest(PROTOCOL),
        "reader": committed(Path("scripts/v6_scope_overlap.py")),
        "parts": {},
    }
    rows = {}
    for name in NAMES:
        words = source.sanitised(source.COHORTS[name], table, download)
        path = source.sentences(name)
        normalized = [[list(a), list(b)] for a, b in words]
        if download:
            write_once(path, normalized)
        if json.loads(path.read_bytes()) != normalized:
            raise ValueError("Changed normalized words")
        items = []
        samples = 0
        for key, label in zip(source.clips(name), words, strict=True):
            data = source.payload(source.ROOT, key, table[key], download)
            wave = source.samples(data)
            samples += len(wave)
            items.append(
                (
                    table[key]["sha"],
                    hashlib.sha256(data).hexdigest(),
                    hashlib.sha256(wave.tobytes()).hexdigest(),
                    label,
                )
            )
        rows[name] = items
        proof["parts"][name] = {
            "transcript": digest(path),
            "recordings": len(items),
            "samples": samples,
            "ordered": hashlib.sha256(json.dumps(items).encode()).hexdigest(),
        }
    coverage = plan["public_file_sha_coverage"]
    pairs = inventory(rows, coverage)
    proof["coverage"] = coverage
    proof["match_digest"] = hashlib.sha256(json.dumps(pairs).encode()).hexdigest()
    if download:
        write_once(source.PANEL, proof)
    elif proof != source.verified():
        raise ValueError("Changed recording fingerprint or overlap")
    print(coverage, digest(source.PANEL))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("prepare", "verify"))
    torch.set_num_threads(1)
    prepare(cli.parse_args().stage == "prepare")
