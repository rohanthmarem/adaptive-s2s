from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if __name__ == "__main__":
    for setting in (
        "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
        "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
    ):
        os.environ[setting] = "1"

import numpy as np

from scripts import v6_perceived_strength_data as data
from scripts import v6_perceived_strength_features as features
from scripts import v6_perceived_strength_replay as replay
from scripts import v6_perceived_strength_score as metrics
from scripts.v6_cache import digest
from scripts.v6_rav_ratings_data import write_once


STAGES = ("fit", "predict", "score", "replay")
RECEIPTS = {
    name: data.PLAN.with_name(f"perceived_strength_{suffix}.json")
    for name, suffix in zip(STAGES, ("fit", "predictions", "test", "replay"), strict=True)
}
MODULES = (
    "scripts/v6_perceived_strength.py",
    "scripts/v6_perceived_strength_data.py",
    "scripts/v6_perceived_strength_features.py",
    "scripts/v6_perceived_strength_score.py",
    "scripts/v6_perceived_strength_replay.py",
    "tests/test_v6_perceived_strength.py",
)


def _committed(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or redirected source or lock: {path}")
    blob = subprocess.check_output(["git", "show", f"HEAD:{path.as_posix()}"])
    if blob != path.read_bytes():
        raise ValueError(f"Commit before the next stage: {path}")
    return hashlib.sha256(blob).hexdigest()


def signature():
    if _committed(data.PLAN) != data.REGISTERED:
        raise ValueError("Transfer preregistration differs")
    plan = json.loads(data.PLAN.read_bytes())
    if (
        list(features.ARMS) != list(plan["arms"])
        or list(features.CONTROLS) != plan["assessment"]["primary_controls"]
        or features.LEGACY != tuple(plan["transfer"]["legacy"]["actors"])
        or list(features.FIELDS[:12]) != plan["descriptors"]["global"]
        or (metrics.SEED, metrics.DRAWS) != (plan["assessment"]["seed"], plan["assessment"]["draws"])
        or any(_committed(Path(path)) != value for path, value in plan["pins"].items())
    ):
        raise ValueError("Changed features, arms, uncertainty or existing inputs")
    return {"plan": data.REGISTERED, "code": {name: _committed(Path(name)) for name in MODULES}}


def previous(stage, sources):
    ancestors = {}
    receipts = {}
    for name in STAGES[:STAGES.index(stage)]:
        path = RECEIPTS[name]
        expected = _committed(path)
        row = json.loads(path.read_bytes())
        if (
            row["study"] != "P51B" or row["stage"] != name or row["sources"] != sources
            or row["ancestors"] != ancestors
        ):
            raise ValueError("Incompatible frozen transfer receipt")
        receipts[name] = row["result"]
        ancestors[name] = expected
    return receipts, ancestors


def _store(stage, **payload):
    data.ROOT.mkdir(parents=True, exist_ok=True)
    path = data.ROOT / f"{stage}.npz"
    if path.is_symlink() or not all(np.isfinite(x).all() for x in payload.values()):
        raise ValueError("Unexpected output path or invalid payload")
    with path.open("xb") as f:
        np.savez(f, **payload)
    return digest(path)


def _load(stage, stamp, schema):
    path = data.ROOT / f"{stage}.npz"
    if path.is_symlink() or not path.is_file() or digest(path) != stamp:
        raise ValueError("Missing or changed private arrays")
    with np.load(path, allow_pickle=False) as z:
        if sorted(z.files) != sorted(schema):
            raise ValueError("Unexpected private fields")
        result = []
        for key, (shape, dtype) in schema.items():
            array = z[key]
            if array.shape != shape or array.dtype != dtype or not np.isfinite(array).all():
                raise ValueError("Malformed private transfer array")
            result.append(array)
    return tuple(result)


def _frozen_fit(prior):
    fit = prior["fit"]
    if fit["models"] != list(features.FITS) or fit["fields"] != list(features.FIELDS):
        raise ValueError("Different coefficient order")
    return _load("fit", fit["artifact"], {
        "coefficients": ((len(features.FITS), 20), np.float64),
        "fingerprints": ((fit["support"]["clips"], 32), np.uint8),
    })


def _frozen_scores(prior):
    pred = prior["predict"]
    if pred["order"] != data.alignment() or pred["arms"] != list(features.ARMS):
        raise ValueError("Different stimulus or control order")
    scores, = _load("predict", pred["artifact"], {"scores": ((1440, len(features.ARMS)), np.float64)})
    return scores


def _fit():
    records = data.inventory()
    cohort = data.training(records)
    target = data.training_labels(records, cohort)
    bank = features.extract(data.active_rows(records, cohort.indices), len(cohort.indices))
    start = time.perf_counter()
    weights = features.fit(bank, target)
    seconds = time.perf_counter() - start
    artifact = _store("fit", coefficients=weights, fingerprints=bank.fingerprints)
    return {
        "support": cohort.support(),
        "fields": list(features.FIELDS),
        "models": list(features.FITS),
        "descriptors": bank.summary(),
        "solve_seconds": seconds,
        "artifact": artifact,
    }


def _predict(prior):
    weights, exclude = _frozen_fit(prior)
    records = data.inventory()
    indices = data.transfer_indices(records)
    bank = features.extract(data.active_rows(records, indices), len(indices), exclude=exclude)
    scores = features.predict(bank, weights, data.official_names())
    if scores.shape != (1440, len(features.ARMS)) or scores.dtype != np.float64:
        raise ValueError("Incorrect prediction matrix")
    return {
        "artifact": _store("predict", scores=scores),
        "order": data.alignment(),
        "arms": list(features.ARMS),
        "shape": list(scores.shape),
        "descriptors": bank.shift(prior["fit"]["descriptors"]),
    }


def _panel_hash(array):
    return hashlib.sha256(array.astype("<i8", copy=False).tobytes()).hexdigest()


def _score(prior):
    scores = _frozen_scores(prior)
    sheet, panel = data.read_panel(data.verified(data.BOOK), data.official_names())
    return {
        "worksheet": sheet,
        "response_sha256": _panel_hash(panel),
        "metrics": metrics.assess(scores, panel),
    }


def _replay(prior):
    scores = _frozen_scores(prior)
    weights, fingerprints = _frozen_fit(prior)
    checks = replay.reproduce(prior["fit"], weights, fingerprints, scores)
    joined = prior["score"]
    names = data.official_names()
    panel = replay.responses(data.verified(data.BOOK), joined["worksheet"], names)
    if _panel_hash(panel) != joined["response_sha256"]:
        raise ValueError("Replayed listener join differs")
    if metrics.assess(scores, panel) != joined["metrics"]:
        raise ValueError("Published report differs from locked raw predictions")
    replay.recount(scores, panel, names, joined["metrics"])
    return checks | {
        "ratings_verified": int(panel.size),
        "decision": joined["metrics"]["decision"],
        "independent_pair_counts_and_intervals": True,
    }


def run(stage):
    path = RECEIPTS[stage]
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    started = datetime.now(timezone.utc)
    start = time.perf_counter()
    sources = signature()
    prior, ancestors = previous(stage, sources)
    if stage == "fit":
        result = _fit()
    elif stage == "predict":
        result = _predict(prior)
    elif stage == "score":
        result = _score(prior)
    else:
        result = _replay(prior)
    if signature() != sources or previous(stage, sources)[1] != ancestors:
        raise ValueError("Inputs changed during processing")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    receipt = {
        "study": "P51B",
        "stage": stage,
        "sources": sources,
        "ancestors": ancestors,
        "runtime": {
            "started_utc": started.isoformat(),
            "ended_utc": datetime.now(timezone.utc).isoformat(),
            "seconds": time.perf_counter() - start,
            "peak_rss_mib": peak / (1024**2 if sys.platform == "darwin" else 1024),
            "numpy": np.__version__,
            "python": sys.version.split()[0],
        },
        "result": result,
    }
    write_once(path, receipt)
    print(json.dumps({
        "path": str(path), "sha256": digest(path), "runtime": receipt["runtime"],
        "decision": result["metrics"]["decision"] if stage == "score" else result.get("decision"),
    }), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    run(parser.parse_args().stage)
