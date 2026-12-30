import argparse
from pathlib import Path

import torch

from scripts import v6_gated_lineage as lineage
from scripts import v6_moment_reader as fit
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

pool = fit.pool
SPEC = fit.SPEC.with_name("moment_attention_lineage.json")
PLAN_SHA = "838580bbcac4441122f308845d3022c1c8feeeba16d10f67c5690ff71a34fa74"


def identities(parts, trained):
    if trained != committed(fit.FIT):
        raise ValueError("Listener fit changed")
    return lineage.deep(parts, pool.sha(fit.FIT))


def predictions(parts, build=False):
    if set(parts) != set(fit.DOMAINS) or (build and fit.PRED.exists()):
        raise ValueError("Invalid panel or already sealed")
    if digest(SPEC) != PLAN_SHA or any(
        digest(Path(path)) != sha for path, sha in committed(SPEC)["pins"].items()
    ):
        raise ValueError("Changed moment inference inputs")
    trained, bases = fit.training()
    stamp = identities(parts, trained) | {
        "lineage": PLAN_SHA,
        "inference": digest(Path(__file__)),
    }
    parent = committed(pool.PRED)
    sources = {}
    arrays = {arm: {} for arm in fit.ARMS}
    for domain in fit.DOMAINS:
        data, source = pool.combine(domain)
        if source != parent["sources"][domain] or source["rows"] != len(
            parts[domain]["actors"]
        ):
            raise ValueError("Historical speech changed")
        projected = fit.pca.transform(data, bases)
        del data
        bank = fit.moments(domain, source["rows"])
        sources[domain] = {
            "ticks": pool.sha(fit.capture.receipt(domain)),
            "views": source["hashes"],
            "rows": source["rows"],
        }
        for arm, model in trained["models"].items():
            z = fit.predict(
                arm, projected, parts[domain], bank, model, trained["metadata"]
            )
            info = stamp | {"arm": arm, "domain": domain, "source": sources[domain]}
            arrays[arm][domain] = fit.baseline.seal(
                fit.path_for(arm, domain), info, z, build
            )
        del projected, bank
    return stamp | {"sources": sources, "arrays": arrays}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=("capture", "replay"))
    command = cli.parse_args().command
    torch.set_num_threads(1)
    result = predictions(fit.prior.src.prior.panel(False), command == "capture")
    if command == "capture":
        write_once(fit.PRED, result)
    elif committed(fit.PRED) != result:
        raise ValueError("Changed acoustic predictions")
    print(command, digest(fit.PRED), flush=True)
