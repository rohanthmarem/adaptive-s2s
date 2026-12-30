from __future__ import annotations

import argparse
import json
import os
import resource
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

from scripts import v6_perceived_strength as previous
from scripts import v6_perceived_strength_data as data
from scripts import v6_perceived_strength_features as light
from scripts import v6_perceived_strength_replay as reference
from scripts import v6_strength_transfer_cache as cache
from scripts import v6_strength_transfer_fit as fit
from scripts import v6_strength_transfer_score as metrics
from scripts.v6_cache import digest
from scripts.v6_rav_ratings_data import write_once


WORK = cache.ROOT / "strength_transfer"
STAGES = ("fit", "predict", "score", "replay")
RECEIPTS = {
    k: cache.PLAN.with_name("strength_transfer_" + v + ".json")
    for k, v in zip(STAGES, ("fit", "predictions", "test", "replay"), strict=True)
}
MODULES = (
    "scripts/v6_strength_transfer.py", "scripts/v6_strength_transfer_cache.py",
    "scripts/v6_strength_transfer_fit.py", "scripts/v6_strength_transfer_score.py",
    "tests/test_v6_strength_transfer.py",
)


def signature():
    plan = cache.registration()
    if (
        previous._committed(cache.PLAN) != cache.REGISTERED or plan["study"] != "P52"
        or tuple(plan["stages"]) != STAGES or tuple(plan["population"]["held_actors"]) != light.LEGACY
        or tuple(plan["cache"]["seed_order"]) != cache.SEEDS or plan["design"] != fit.DESIGN
        or plan["design"]["prosody"] != list(light.ARMS) or len(set(fit.ARMS)) != len(fit.ARMS)
        or any(previous._committed(Path(k)) != v for k, v in plan["pins"].items())
    ):
        raise ValueError("Different registered sources, order or design")
    return {"plan": cache.REGISTERED, "code": {k: previous._committed(Path(k)) for k in MODULES}}


def ancestors(stage, sources):
    prior, hashes = {}, {}
    for name in STAGES[:STAGES.index(stage)]:
        path = RECEIPTS[name]
        stamp = previous._committed(path)
        row = json.loads(path.read_bytes())
        if (
            row["study"] != "P52" or row["stage"] != name or row["sources"] != sources
            or row["ancestors"] != hashes
        ):
            raise ValueError("Wrong predecessor or implementation changed between stages")
        prior[name], hashes[name] = row["result"], stamp
    return prior, hashes


def store(stage, **fields):
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / (stage + ".npz")
    if WORK.is_symlink() or not all(np.isfinite(a).all() for a in fields.values()):
        raise ValueError("Redirected directory or nonfinite private arrays")
    with path.open("xb") as handle:
        np.savez(handle, **fields)
    return digest(path)


def _load(stage, prior, expected):
    if WORK.is_symlink():
        raise ValueError("Redirected private directory")
    packet = cache._packet(WORK / (stage + ".npz"), prior[stage]["artifact"])
    if packet.keys() != expected.keys() or any(
        packet[k].shape != shape or packet[k].dtype != dtype or not np.isfinite(packet[k]).all()
        for k, (shape, dtype) in expected.items()
    ):
        raise ValueError("Unrecognized private array schema")
    return packet


def _frozen_fit(prior):
    if prior["fit"]["widths"] != fit.WIDTHS or prior["fit"]["arms"] != list(fit.WIDTHS):
        raise ValueError("Invalid training arm assignment")
    return _load("fit", prior, {
        "weights": ((fit.TOTAL,), np.float64), "fingerprints": ((885, 32), np.uint8),
    })


def _scores(prior):
    row = prior["predict"]
    if row["order"] != data.alignment()["legacy"] or row["arms"] != list(fit.ARMS):
        raise ValueError("Wrong held clip or arm order")
    return _load("predict", prior, {"scores": ((300, len(fit.ARMS)), np.float64)})["scores"]


def _prosody():
    earlier, _ = previous.previous("predict", previous.signature())
    weights, hashes = previous._frozen_fit(earlier)
    return earlier["fit"]["support"], weights, hashes


def _inputs(records, selected, split, replay, exclude=(), exclude_views=()):
    layout = cache.layout(records, selected, split)
    bank = light.extract(
        data.active_rows(records, selected), len(selected),
        describe=reference.scalar_features if replay else light.features, exclude=exclude,
    )
    views, fingerprints = cache.recover(layout, exclude_views)
    logits, parity = cache.listener_logits(layout, views)
    return bank, fit.designs(views, logits, bank), fingerprints, parity


def _train(replay):
    records = data.inventory()
    support, frozen, hashes = _prosody()
    cohort = data.training(records)
    if cohort.support() != support or support["order"] != cache.registration()["population"]["order"]:
        raise ValueError("Different fit support from P51B")
    bank, values, fingerprints, _ = _inputs(records, cohort.indices, cache.DEV, replay)
    if replay:
        indices, target = reference._cohort(records, support)
        if tuple(indices) != cohort.indices:
            raise ValueError("Independent training identities differ")
    else:
        target = data.training_labels(records, cohort)
    raw = reference.refit(bank, target) if replay else light.fit(bank, target)
    if not np.array_equal(bank.fingerprints, hashes) or not np.allclose(raw, frozen, atol=1e-6, rtol=1e-8):
        raise ValueError("Different acoustic input or P51B reference fit")
    start = time.perf_counter()
    weights, ranks = fit.fit(values, target, replay)
    seconds = time.perf_counter() - start
    return weights, fingerprints, raw, {
        "support": support, "ranks": ranks, "widths": fit.WIDTHS, "arms": list(fit.WIDTHS),
        "prosody_fit_verified": True, "solve_and_rank_seconds": seconds,
    }


def _predict(weights, fingerprints, replay_prosody=None):
    records = data.inventory()
    _, prosody, hashes = _prosody()
    indices = cache.held_indices(records)
    names = data.official_names(light.LEGACY)
    replay = replay_prosody is not None
    bank, values, predicted_hashes, parity = _inputs(records, indices, cache.HELD, replay, hashes, fingerprints)
    start = time.perf_counter()
    if replay:
        scores = fit.reconstruct(values, weights, bank, replay_prosody, names)
    else:
        scores = fit.predict(values, weights, bank, prosody, names)
    seconds = time.perf_counter() - start
    return scores, {
        "order": data.identifiers(names), "actors": list(light.LEGACY),
        "clips": len(indices), "pairs": len(indices) // 2, "arms": list(fit.ARMS),
        "max_held_empty_logit_error": parity, "seeds": list(cache.SEEDS),
        "identical_argmax": True, "v4_unique": len(bank.fingerprints),
        "combined_unique": len(predicted_hashes), "train_overlap": 0,
        "ridge_scoring_seconds": seconds,
    }


def _replay(prior):
    frozen = _frozen_fit(prior)
    weights, fingerprints, prosody, _ = _train(True)
    if not np.array_equal(fingerprints, frozen["fingerprints"]):
        raise ValueError("Different training bank on replay")
    scores, _ = _predict(weights, fingerprints, prosody)
    locked = _scores(prior)
    error = reference.compare(scores, locked)
    row = prior["score"]
    panel = reference.responses(data.verified(data.BOOK), row["worksheet"], data.official_names(light.LEGACY))
    if previous._panel_hash(panel) != row["response_sha256"] or metrics.assess(locked, panel) != row["metrics"]:
        raise ValueError("Different response join or published estimates")
    metrics.recount(locked, panel, row["metrics"])
    return {
        "max_score_error": error, "verified_scores": int(locked.size), "pair_directions": int(locked.size // 2),
        "ratings": int(panel.size), "contrasts": len(metrics.comparisons()), "exact_recount": True,
    }


def evaluate(stage, prior):
    if stage == "fit":
        weights, fingerprints, _, report = _train(False)
        return report | {"artifact": store(stage, weights=weights, fingerprints=fingerprints)}
    if stage == "predict":
        scores, report = _predict(**_frozen_fit(prior))
        return report | {"artifact": store(stage, scores=scores)}
    if stage == "score":
        scores = _scores(prior)
        sheet, panel = metrics.load_panel(data.verified(data.BOOK), data.official_names(light.LEGACY))
        return {
            "worksheet": sheet, "response_sha256": previous._panel_hash(panel),
            "metrics": metrics.assess(scores, panel),
        }
    if stage == "replay":
        return _replay(prior)
    raise ValueError("Unknown transfer stage")


def run(stage):
    path = RECEIPTS[stage]
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    started = datetime.now(timezone.utc)
    start = time.perf_counter()
    sources = signature()
    prior, hashes = ancestors(stage, sources)
    result = evaluate(stage, prior)
    if signature() != sources or ancestors(stage, sources)[1] != hashes:
        raise ValueError("Sources or receipts changed during execution")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    runtime = {
        "started_utc": started.isoformat(), "ended_utc": datetime.now(timezone.utc).isoformat(),
        "seconds": time.perf_counter() - start,
        "peak_rss_mib": peak / (1024**2 if sys.platform == "darwin" else 1024),
        "numpy": np.__version__, "python": sys.version.split()[0],
    }
    write_once(path, {
        "study": "P52", "stage": stage, "sources": sources, "ancestors": hashes,
        "runtime": runtime, "result": result,
    })
    print(json.dumps({"path": str(path), "sha256": digest(path), "runtime": runtime}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    run(parser.parse_args().stage)
