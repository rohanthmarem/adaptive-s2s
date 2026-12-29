import argparse
from pathlib import Path

import torch

from scripts import v6_gated_lineage as lineage
from scripts import v6_gated_stream as replay
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed


def validate():
    return replay.validate() | {
        "lineage": sha(lineage.SOURCE),
        "timing": sha(Path("scripts/v6_gated_timing.py")),
    }


def run(verify):
    if not verify and (replay.OUT.exists() or replay.ROOT.exists()):
        raise ValueError("Refuse to replace a prior run")
    saved = committed(replay.OUT) if verify else None
    earlier = committed(replay.previous.OUT)
    meta = validate()
    frozen = committed(replay.pool.PRED)
    parts = replay.fit.prior.src.prior.panel(False)
    lineage.require(lineage.gated(parts), frozen)
    result = {"inputs": meta, "arms": {}}
    for arm in replay.CFG["arms"]:
        prior = None if saved is None else saved["arms"][arm]
        data = replay.measure(arm, parts, frozen, meta, prior)
        replay.check_lengths(data, earlier["arms"][replay.BASE[arm]])
        result["arms"][arm] = data
        group = data["corpora"]["all"]
        print(
            arm,
            group["pass"],
            group["top1"],
            group["score_max_error"],
            group["time"]["p95"],
            flush=True,
        )
    if validate() != meta or (verify and saved != result):
        raise ValueError("Changed streaming run or restored score traces")
    if not verify:
        write_once(replay.OUT, result)
    print(digest(replay.OUT), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    torch.set_num_threads(1)
    run(cli.parse_args().verify)
