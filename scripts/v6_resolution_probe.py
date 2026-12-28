import argparse
import time
from pathlib import Path

import numpy as np
import torch

from scripts import run_v6_resolution as job
from scripts import v6_language_data as language
from scripts import v6_language_fit as fit
from scripts import v6_language_score as metrics
from scripts import v6_resolution_aesdd as speech
from scripts import v6_resolution_bank as bank
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

PRED = job.PLAN.with_name("resolution_predictions.json")


def recipe():
    plan = job.design()["evaluation"]
    if plan["readout"] != fit.RECIPE or plan["paired_seeds"] != language.SPEC["folds"]["seeds"]:
        raise ValueError("Probe recipe drift")
    return plan


def predict(path, rows, mode, seed):
    ids = np.asarray([v[0] for v in rows])
    y = torch.tensor([v[2] for v in rows])
    inputs = fit.load_frames(path)
    if len(inputs.segments) != len(y):
        raise ValueError("Missing utterance in readout")
    torch.manual_seed(fit.RECIPE["init"])
    rng = torch.Generator().manual_seed(fit.RECIPE["init"])
    held, probs, info = [], [], []
    for cut in speech.folds(ids, seed, mode):
        epoch, best, scores = fit.train(inputs, y, cut, 5, rng)
        held.append(cut[2])
        probs.append(scores.numpy())
        info.append((epoch, best, len(cut[1]), len(cut[2])))
    return {"held": np.concatenate(held), "fit": np.array(info), "probs": np.concatenate(probs)}


def validate(payload, cuts, n):
    if (
        set(payload) != {"held", "fit", "probs"}
        or payload["held"].dtype.kind not in "iu"
        or payload["fit"].dtype.kind not in "iu"
        or not np.array_equal(np.sort(payload["held"]), np.arange(n))
    ):
        raise ValueError("Non-exhaustive classification panel")
    metrics.check(payload, cuts, 5)


def exposure(rows, keys, mode, seed):
    actors = np.array([r[0] for r in rows])
    codes = np.asarray(keys)
    if len(codes) != len(actors):
        raise ValueError("Missing wave identity")
    count = 0
    for train, valid, test in speech.folds(actors, seed, mode):
        seen = set(codes[np.concatenate([train, valid])])
        count += sum(k in seen for k in codes[test])
    return count


def tasks(arm):
    root = speech.ROOT / "probe" / arm
    p = recipe()
    path = bank.verified(arm)
    common = {
        "plan": digest(job.PLAN),
        "panel": digest(speech.PANEL),
        "bank": digest(path),
        "bank_stamp": digest(path.with_suffix(".json")),
        "code": {
            Path(file).name: digest(Path(file))
            for file in (__file__, fit.__file__, metrics.__file__, bank.__file__)
        },
        "arm": arm,
    }
    for mode in ("speaker", "clip"):
        for seed in p["paired_seeds"]:
            yield root / f"{mode}-{seed}.npz", path, {**common, "mode": mode, "seed": seed}


def run(arm, seconds):
    start = time.monotonic()
    rows = speech.verified()
    actors = np.array([r[0] for r in rows])
    for output, path, info in tasks(arm):
        if not cached(output, info):
            if time.monotonic() - start >= seconds:
                print("Paused", arm, info["mode"], info["seed"], flush=True)
                return
            data = predict(path, rows, info["mode"], info["seed"])
            validate(data, list(speech.folds(actors, info["seed"], info["mode"])), len(rows))
            save(output, info, data)
        print(arm, info["mode"], info["seed"], round(time.monotonic() - start, 2), flush=True)


def ledger():
    p = recipe()
    rows = speech.verified()
    actors = np.asarray([r[0] for r in rows])
    keys = bank.keys()
    duplicates = {
        mode: [exposure(rows, keys, mode, s) for s in p["paired_seeds"]]
        for mode in ("speaker", "clip")
    }
    if any(duplicates["speaker"]):
        raise ValueError("Cross-speaker exposure")
    records = {}
    for arm in bank.arms():
        for output, path, info in tasks(arm):
            if not cached(output, info):
                raise ValueError(f"Missing probe {output.stem} for {arm}")
            cuts = list(speech.folds(actors, info["seed"], info["mode"]))
            with np.load(output, allow_pickle=False) as z:
                validate(z, cuts, len(rows))
            records[str(output.relative_to(speech.ROOT))] = [
                digest(output),
                digest(output.with_suffix(".json")),
            ]
    return {
        "plan": digest(job.PLAN),
        "parent": digest(job.LOCK),
        "panel": digest(speech.PANEL),
        "rows": len(rows),
        "folds": len(set(actors)) + 10,
        "duplicates_in_fit_or_validation": duplicates,
        "prediction_count": len(records) * len(rows),
        "items": records,
    }


def sealed():
    receipt = committed(PRED)
    if receipt != ledger():
        raise ValueError("Predictions no longer match committed panel")
    return receipt


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=(*bank.arms(), "freeze", "verify"))
    parser.add_argument("--seconds", type=int, default=300)
    args = parser.parse_args()
    if args.seconds <= 0:
        raise ValueError("Invalid time limit")
    if args.mode in ("freeze", "verify"):
        receipt = ledger() if args.mode == "freeze" else sealed()
        if args.mode == "freeze":
            write_once(PRED, receipt)
        print(receipt["rows"], receipt["prediction_count"], digest(PRED))
    else:
        run(args.mode, args.seconds)
