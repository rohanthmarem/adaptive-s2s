from __future__ import annotations

import argparse
import gc
import io
import json
import resource
import sys
from time import perf_counter

from scripts.maptask_context import OUTPUT
from scripts.maptask_context_report import FIT_DIR, LOCK, variants
from scripts.maptask_download import checksum, read_checked, save

ORIGINAL = "17561ea04724cd9cc8bc6351170ced5e23858220d8ac8f6f6d71b5bb419a91a0"
FOLDER = OUTPUT / "sensitivity"
VIEWS = ("full", "none")
STEPS = 600


def refit(view):
    import numpy as np

    from scripts import maptask_context_fit as solver

    started = perf_counter()
    if view not in VIEWS:
        raise ValueError("Only the original primary and control may be refit")
    lock = json.loads(read_checked(LOCK, ORIGINAL))
    arm = "alpha157/" + view
    old = json.loads(read_checked(FIT_DIR / (arm + ".json"), lock["scores"][arm]))
    ids, x, z, folds, y, instruction, paired, replies = solver.inputs("alpha157")
    if ids != old["ids"]:
        raise ValueError("Changed evaluation identity")
    gc.collect()
    sparse = solver.matrix("train", view)
    previous = solver.METHOD
    try:
        solver.METHOD = {**previous, "maxiter": STEPS}
        stats, recalibrated = solver.calibration(x, sparse, folds, y, paired, instruction)
        target, stats["target"] = solver.fit(x, sparse, y, 2)
        use = replies >= 0
        reply, stats["next_reply"] = solver.fit(x[use], sparse[use], replies[use], 1)
    finally:
        solver.METHOD = previous
    del sparse, x
    gc.collect()
    prefix = FOLDER / view
    blob = io.BytesIO()
    np.savez(
        blob,
        target_center=target[0],
        target_scale=target[1],
        target_weights=target[2],
        reply_center=reply[0],
        reply_scale=reply[1],
        reply_weights=reply[2],
    )
    save(prefix.with_suffix(".npz"), blob.getvalue())
    data = {
        "original": ORIGINAL,
        "arm": arm,
        "ids": ids,
        "rules": old["rules"],
        "recalibrated": recalibrated,
        "maxiter": STEPS,
        "fits": stats,
        "scores": {},
        "model": checksum(prefix.with_suffix(".npz")),
    }
    for key in variants(view):
        mat = solver.matrix(key, view)
        data["scores"][key] = {
            "target": solver.predict(target, z, mat).tolist(),
            "next_reply": solver.predict(reply, z, mat)[:, 0].tolist(),
        }
        del mat
    path = prefix.with_suffix(".json")
    save(path, json.dumps(data, sort_keys=True, allow_nan=False).encode())
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    return {
        "view": view,
        "sha256": checksum(path),
        "peak_mib": round(peak, 2),
        "elapsed": round(perf_counter() - started, 4),
        "iterations": {k: r["iterations"] for k, r in stats.items()},
        "capped": [k for k, r in stats.items() if not r["success"]],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("view", choices=VIEWS)
    print(json.dumps(refit(parser.parse_args().view), sort_keys=True))
