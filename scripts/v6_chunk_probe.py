import argparse
import time
from pathlib import Path

import numpy as np
import torch

from scripts import v6_chunk_transfer as study
from scripts import v6_innovation_probe as polish
from scripts import v6_surrey_capture as surrey
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed


def record(path):
    marker = path.with_suffix(".json")
    if any(p.is_symlink() or not p.is_file() for p in (marker, path)):
        raise ValueError("Missing or linked prediction archive")
    return {"sha": digest(path), "marker": digest(marker)}


def bound(path, pin):
    if any(pin.get(k) != v for k, v in record(path).items()):
        raise ValueError("Source archive changed")
    return path


def reference_splits():
    return committed(surrey.FEATURES)["splits"]


def schedule(arm, splits):
    recipe = study.DESIGN["surrey"]
    if (
        arm not in study.DESIGN["arms"]
        or set(splits) != set(recipe["protocols"])
        or any(len(trials) != recipe["trials"] for trials in splits.values())
    ):
        raise ValueError("Unregistered readout or splits")
    root = study.ROOT / "predictions" / "surrey" / arm
    keys = surrey.data.expected()
    for mode in recipe["protocols"]:
        for i, expected in enumerate(splits[mode]):
            cuts = list(surrey.data.cuts(keys, mode, i))
            if surrey.split_id(cuts) != expected:
                raise ValueError("Speaker or transcript split changed")
            yield (
                root / f"{mode}-{i}.npz",
                {"arm": arm, "mode": mode, "repeat": i, "cut": expected},
                cuts,
            )


def polish_matrix(arm, states, n, size):
    width = 2176 if arm.endswith("_fused") else 1536
    if (
        arm not in study.DESIGN["arms"]
        or states.shape != (size, width)
        or states.dtype != np.float64
        or not np.isfinite(states).all()
        or n.shape != (size,)
        or n.dtype.kind not in "iu"
        or not len(n)
        or n.min() < 1
    ):
        raise ValueError("Unexpected Polish feature coverage")
    return states


def binding(corpus, arm):
    lock = committed(study.FEATURES)
    if lock["reader"] != digest(Path(study.__file__)) or lock["plan"] != digest(study.PLAN):
        raise ValueError("Changed feature recipe")
    p = bound(study.file(corpus, arm), lock["banks"][corpus][arm])
    return p, {
        "lock": digest(study.FEATURES),
        "arm": arm,
        "corpus": corpus,
        "probe": sha(Path("scripts/v6_chunk_probe.py")),
        "implementations": {
            p.name: digest(p)
            for p in map(
                Path,
                (
                    surrey.__file__,
                    surrey.data.__file__,
                    surrey.fit.__file__,
                    polish.__file__,
                    polish.panel.__file__,
                ),
            )
        },
        "numpy": np.__version__,
        "torch": str(torch.__version__),
    }


def polish_prediction(arm, build):
    p, stamp = binding("polish", arm)
    path = study.ROOT / "predictions" / "polish" / (arm + ".npz")
    rows = polish.panel.checked()

    def predict():
        with np.load(p, allow_pickle=False) as z:
            x = polish_matrix(arm, z["states"], z["lengths"], len(rows))
            if not np.array_equal(z["lengths"], study.grid("polish")):
                raise ValueError("Polish tick order differs")
        return {"logits": polish.crossfit(x, rows), "speakers": rows[:, 0]}

    if build:
        surrey.store_once(path, stamp, predict)
    actual = study.chunk.block(path, stamp, False)
    polish.check(actual, rows)
    return path, actual["logits"]


def english_predictions(arm, build, deadline=None):
    p, stamp = binding("surrey", arm)
    for path, ident, cuts in schedule(arm, reference_splits()):
        if deadline is not None and time.monotonic() >= deadline:
            print("paused", arm, path.stem, flush=True)
            return
        meta = stamp | ident
        if build:
            surrey.store_once(
                path,
                meta,
                lambda info=ident: surrey.predict(
                    p, surrey.data.expected(), info["mode"], info["repeat"]
                ),
            )
        actual = study.chunk.block(path, meta, False)
        surrey.check_predictions(actual, cuts)
        yield path, ident, actual["probs"][np.argsort(actual["held"])]


def ledger():
    study.verify()
    surrey.verified()
    polish.sealed()
    receipts = {}
    for arm in study.DESIGN["arms"]:
        path, _ = polish_prediction(arm, False)
        receipts["polish/" + arm] = record(path)
        for path, _, _ in english_predictions(arm, False):
            receipts["surrey/" + arm + "/" + path.stem] = record(path)
    cfg = study.DESIGN["surrey"]
    if len(receipts) != len(study.DESIGN["arms"]) * (1 + len(cfg["protocols"]) * cfg["trials"]):
        raise ValueError("Incomplete paired comparison")
    return {
        "features": digest(study.FEATURES),
        "controls": [digest(surrey.data.LOCK), digest(polish.PRED)],
        "files": receipts,
    }


def verified():
    result = committed(study.PRED)
    if result != ledger():
        raise ValueError("Incomplete or mismatched prediction ledger")
    return result


def run(action, arm, seconds):
    start = time.monotonic()
    if action == "seal":
        write_once(study.PRED, ledger())
        print(digest(study.PRED))
        return
    if action == "verify":
        print(len(verified()["files"]), digest(study.PRED))
        return
    if study.PRED.exists() or arm not in study.DESIGN["arms"] or not 0 < seconds <= 5400:
        raise ValueError("Invalid request or sealed predictions")
    if action == "polish":
        path, logits = polish_prediction(arm, True)
        print(path, logits.shape, digest(path))
    elif action == "surrey":
        for path, _, _ in english_predictions(arm, True, start + seconds):
            print(path.stem, round(time.monotonic() - start, 2), flush=True)
    else:
        raise ValueError("Unknown readout")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["polish", "surrey", "seal", "verify"])
    cli.add_argument("arm", nargs="?", choices=study.DESIGN["arms"])
    cli.add_argument("--seconds", type=int, default=4800)
    args = cli.parse_args()
    torch.set_num_threads(1)
    run(args.action, args.arm, args.seconds)
