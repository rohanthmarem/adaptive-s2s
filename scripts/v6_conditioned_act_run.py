from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter


THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")
if __name__ == "__main__":
    for variable in THREADS:
        os.environ[variable] = "1"

import numpy as np

from scripts import v6_conditioned_act_data as language
from scripts import v6_conditioned_act_replay as replay
from scripts import v6_conditioned_act_score as grade
from scripts import v6_reasoning_acts as legacy
from scripts import v6_reasoning_acts_replay as original_replay
from scripts import v6_reasoning_acts_store as store
from scripts.v6_reasoning_acts_inputs import digest, validate_probs


PLAN = store.PLAN.with_name("conditioned_act_plan.json")
PLAN_SHA = "318dde3c9ab31d2df56929ec2b9cdc4b535edfc02e2f472e4a736a9bab18e5db"
ROOT = store.PRIVATE / "conditioned_act"
STAGES = ("fit", "predict", "score", "replay")
SOURCES = (
    "scripts/v6_conditioned_act.py", "scripts/v6_conditioned_act_data.py", "scripts/v6_conditioned_act_score.py",
    "scripts/v6_conditioned_act_replay.py", "scripts/v6_conditioned_act_run.py", "tests/test_v6_conditioned_act.py",
)


def registration():
    if store.committed(PLAN) != PLAN_SHA:
        raise ValueError("Changed P60 registration")
    plan = json.loads(PLAN.read_bytes())
    sources = {path: store.committed(store.PROJECT / path) for path in SOURCES}
    return plan, {
        "plan": PLAN_SHA, "source": sources, "P54C_source": store.sources(),
        "python": sys.version, "numpy": np.__version__, "threads": 1,
    }


def receipt(stage):
    return PLAN.with_name(f"conditioned_act_{stage}.json")


def chain(stage, identity):
    signed, reports = {}, {}
    for earlier in STAGES[:STAGES.index(stage)]:
        path = receipt(earlier)
        stamp = store.committed(path)
        report = json.loads(path.read_bytes())
        if (
            report["binding"] != {**identity, "receipts": signed} or report["study"] != "P60"
            or report["stage"] != earlier or report["promotion"] is not False or report["deployment"] is not False
            or store.sha(path) != stamp
        ):
            raise ValueError("Broken P60 receipt chain")
        signed[earlier], reports[earlier] = stamp, report
    return {**identity, "receipts": signed}, reports


def archive(stage, arrays, binding):
    path = store.local(ROOT / (stage + ".npz"))
    if not path.exists():
        store.save(path, arrays, binding, {})
    saved, proof = store.load(path, binding)
    if digest(arrays) != digest(saved):
        raise ValueError("Changed or conflicting private archive")
    return proof["sha"]


def load(stage, records):
    saved = records[stage]
    arrays, _ = store.load(ROOT / (stage + ".npz"), saved["binding"], saved["sha"])
    return arrays


def frozen(root, pins):
    blind, proof = legacy._blind(root)
    stamp, fitted = store.sealed("fit")
    if (
        proof["predict"] != pins["acts_predict.json"] or proof["fit"] != stamp or stamp != pins["acts_fit.json"]
        or proof["source"] != fitted["binding"]["source"] or proof["held"]["capture"] != pins["acts_audio.json"]
        or store.committed(PLAN.with_name("acts_audio.json")) != pins["acts_audio.json"]
        or proof["source"]["experiments/encoder_v6/reasoning_acts_plan.json"] != pins["reasoning_acts_plan.json"]
    ):
        raise ValueError("Unregistered P54C fit or predictions")
    cheap, report = store.load(legacy._job(root, "cheap"), fitted["binding"], fitted["cheap"]["sha"])
    train, held = proof["train"], proof["held"]
    train_valid = cheap["sequence"].any(axis=1)
    held_valid = blind["full"].any(axis=1)
    if (
        report != fitted["cheap"] or train_valid.shape != (train["rows"],) or held_valid.shape != (held["rows"],)
        or train_valid.sum() != train["available"] or held_valid.sum() != held["available"]
        or train["rows"] != 3780 or held["rows"] != 2016 or held["available"] != 1983
        or len(set(map(bytes, cheap["id"]))) != train["rows"]
        or set(map(bytes, cheap["id"])).intersection(map(bytes, blind["id"]))
    ):
        raise ValueError("Changed audio masks or overlapping ids")
    for route in ("full", "light"):
        validate_probs(cheap["oof." + route], train_valid)
        validate_probs(blind[route], held_valid)
        if report["routes"][route]["valid"] != train["available"]:
            raise ValueError("Wrong out-of-fold population")
    evidence = {
        "fit": stamp, "predict": proof["predict"], "classifier": report["sha"],
        "oof": digest({k: v for k, v in cheap.items() if k.startswith("oof.")}),
        "posteriors": digest({k: blind[k] for k in ("id", "full", "light")}),
        "train": train, "held": held,
    }
    return blind, proof, evidence


def predict(model, blind):
    return language.cross(model, language.held_texts(), blind["id"], blind["full"], blind["light"])


def references(root, plan, proof, blind):
    score_sha, scored = store.sealed("score")
    replay_sha, verified = store.sealed("replay")
    if (
        score_sha != plan["pins"]["acts_score.json"] or replay_sha != plan["pins"]["acts_replay.json"]
        or scored["binding"] != proof or verified["score"] != score_sha
    ):
        raise ValueError("Changed original join")
    key, _ = store.load(root / "joined/key.npz", proof, scored["key"])
    data = grade.Joined(key, blind["id"])
    if not np.array_equal(data.valid, blind["full"].any(axis=1)):
        raise ValueError("Key and blind masks differ")
    reference = legacy.grade(data, blind, data.acts, key["native"])
    floor = store.scope()["minimum_coverage"]
    passed = all(proof[s]["coverage"] >= floor for s in ("train", "held"))
    reference["evidence"]["coverage_pass"] = passed
    if not passed:
        reference["evidence"]["added_value"] = False
    if reference != scored["results"] or original_replay.reconcile(blind, key, reference) != verified["checks"]:
        raise ValueError("P54C score or replay drift")
    for name, expected in plan["known_P54C_full_strict4"].items():
        actual = reference["full"]["groups"] if name == "n" else reference["full"]["metrics"][name]["strict4"]["correct"]
        if actual != expected:
            raise ValueError("Unexpected P54C strict4 result")
    return key, data, reference, {"score": score_sha, "replay": replay_sha, "key": scored["key"]}


def execute(stage, root, binding, records, plan):
    if stage == "fit":
        model, diagnostics = language.train()
        return {"sha": archive(stage, model, binding), "diagnostics": diagnostics}
    model = load("fit", records)
    blind, proof, frozen_info = frozen(root, plan["pins"])
    if stage == "predict":
        predicted = predict(model, blind)
        return {
            "sha": archive(stage, predicted, binding), "blind": True, "P54C": frozen_info,
            "anonymous_grid": list(predicted["marginal"].shape),
        }
    if records["predict"]["blind"] is not True or records["predict"]["P54C"] != frozen_info:
        raise ValueError("Incorrect prediction dependencies")
    predicted = load("predict", records)
    if stage == "replay":
        rebuilt, diagnostics = language.train()
        if digest(model) != digest(rebuilt) or diagnostics != records["fit"]["diagnostics"]:
            raise ValueError("Sealed text fit did not reproduce")
        if digest(predict(rebuilt, blind)) != digest(predicted):
            raise ValueError("Blind arrays did not reproduce")
    key, data, reference, stamps = references(root, plan, proof, blind)
    results = grade.score(data, blind, predicted, reference, plan)
    if stage == "score":
        return {"P54C": stamps, "results": results}
    if results != records["score"]["results"] or stamps != records["score"]["P54C"]:
        raise ValueError("Changed score or score dependencies")
    return {
        "fit_reproduced": True, "blind_reproduced": True, "score_reproduced": True,
        "checks": replay.reconcile(blind, key, predicted, results),
    }


def run(stage, p54_root=legacy.ROOT):
    start = perf_counter()
    path = store.local(ROOT / receipt(stage).name)
    if path.exists() or receipt(stage).exists() or receipt(stage).is_symlink():
        raise FileExistsError("Stage already recorded")
    if any(os.environ.get(key) != "1" for key in THREADS):
        raise ValueError("Use the single-threaded module entry point")
    plan, identity = registration()
    binding, records = chain(stage, identity)
    report = execute(stage, store.local(p54_root), binding, records, plan)
    if registration()[1] != identity or chain(stage, identity)[0] != binding:
        raise ValueError("Inputs changed during stage")
    peak = store.peak_bytes()
    if peak >= 540 * 1024**2:
        raise MemoryError("P60 exceeded its RSS budget")
    payload = {
        **report, "binding": binding, "stage": stage, "study": "P60", "status": plan["status"],
        "promotion": False, "deployment": False, "seconds": perf_counter() - start, "peak_rss_bytes": peak,
    }
    raw = (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    store._atomic(path, lambda stream: stream.write(raw))
    print(stage, path, store.sha(path), round(payload["seconds"], 3), peak, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--p54-root", type=Path, default=legacy.ROOT)
    args = parser.parse_args()
    run(args.stage, args.p54_root)
