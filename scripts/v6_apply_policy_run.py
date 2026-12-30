from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
if __name__ == "__main__":
    for name in THREADS:
        os.environ[name] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np

from scripts import v6_apply_policy as model
from scripts import v6_apply_policy_capture as capture
from scripts import v6_apply_policy_data as data
from scripts import v6_apply_policy_fit as training
from scripts import v6_scope_choice_run as prior
from scripts import v6_semantic_act_encoder as nli
from scripts.v6_cache import digest
from scripts.v6_factor_choice_run import _new
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed, write_once
from scripts.v6_tone_memory_fit import fingerprint


PROTOCOL = "c580da012ba3c402007d36a658d53dc4eac2b1ce7dabab411dd9a489c42abd17"
PLAN = Path("experiments/encoder_v6/apply_policy_plan.json")
SOURCE = PLAN.with_name("apply_policy_sources.json")
FIT = PLAN.with_name("apply_policy_fit.json")
PRED = PLAN.with_name("apply_policy_predictions.json")
SCORE = PLAN.with_name("apply_policy_score.json")
WORK = Path("out/encoder_v6/apply_policy")
WEIGHTS = WORK / "state.npz"
ARTIFACT = WORK / "predictions.npz"
VERIFIED = WORK / "verified.json"
FIT_KEYS = (*model.SHAPES, "out_of_fold")


def preflight():
    if (
        sha(PLAN) != PROTOCOL or any(os.environ.get(name) != "1" for name in THREADS)
        or os.environ.get("TOKENIZERS_PARALLELISM") != "false"
    ):
        raise ValueError("P79 requires its frozen registration and a single CPU thread")
    plan = committed(PLAN)
    lock = committed(SOURCE)
    fit = plan["training"]
    if (
        plan["study"] != "P79" or plan["promotion"] or plan["deployment"]
        or plan["primary"] != model.HEADS[0] or plan["heads"] != list(model.HEADS)
        or plan["evaluation"]["panels"] != list(prior.PANELS)
        or plan["runtime"]["limit_bytes"] != nli.LIMIT or plan["runtime"]["threads"] != 1
        or plan["runtime"]["encoder_protocol"] != nli.PROTOCOL
        or fit["added"] != data.ADDED or fit["layouts"] != list(data.LAYOUTS) or fit["selection"]
        or fit["seed"] != data.SEED or fit["ridge"]["regularization"] != training.LAMBDA
        or fit["ridge"]["scale_floor"] != training.SCALE
        or lock["study"] != "P79" or lock["plan"] != PROTOCOL or set(lock["sources"]) != set(plan["sources"])
        or set(lock["sources"]) & set(plan["pins"])
    ):
        raise ValueError("P79 registration mismatch")
    for name, expected in (plan["pins"] | lock["sources"]).items():
        path = Path(name)
        if path.resolve() != path.absolute() or sha(path) != expected:
            raise ValueError(f"Changed P79 dependency {name}")
    inherited = prior.preflight()
    nli.verify_assets()
    nli.rss()
    return {"study": "P79", "plan": PROTOCOL, "source": sha(SOURCE), "frozen": inherited}


def fit():
    start = time.perf_counter()
    _new(WEIGHTS, FIT, ARTIFACT, PRED, VERIFIED, SCORE)
    registration = preflight()
    environment = prior._environment()
    parents = prior._parents()
    identity = prior._identity(parents)
    p68, _, lexical, rank = parents
    encoder = nli.Encoder()
    with model.reader() as rows:
        ready = time.perf_counter()
        arrays, diagnostics = training.learn(p68, lexical, rank, rows=rows, encoder=encoder)
        duration = time.perf_counter() - ready
    if prior._identity(parents) != identity or preflight() != registration:
        raise ValueError("Changed P79 training dependency")
    return prior._write(WEIGHTS, FIT, arrays, {
        **registration, "parents": identity, "environment": environment, "diagnostic": diagnostics,
        "train_seconds": duration, "cost": prior._cost(start, encoder),
        "bytes": sum(arrays[k].nbytes for k in model.SHAPES),
    })


def _load(registration, parents):
    binding = registration | {"parents": prior._identity(parents), "environment": prior._environment()}
    arrays, record = prior._read(WEIGHTS, FIT, FIT_KEYS, binding)
    oof = arrays.pop("out_of_fold")
    if (
        oof.shape != (data.ADDED, len(model.HEADS)) or oof.dtype != np.int64
        or (oof < -1).any() or (oof > 2).any()
        or record["bytes"] != sum(a.nbytes for a in arrays.values())
        or not 0 < record["train_seconds"] <= record["cost"]["seconds"]
    ):
        raise ValueError("Invalid P79 fit")
    state = model.State(parents[0], parents[2], parents[3], arrays)
    model.validate(state)
    return state


def load():
    return _load(preflight(), prior._parents())


def _fields(panel):
    alignment = ("topic", *prior.CUES) if panel == "P59" else ("prompt", "posterior", "available")
    return (*capture.SCHEMA, *("base_" + k for k in capture.frozen.SCHEMA), *alignment)


def keys():
    return tuple(f"{p}__{k}" for p in prior.PANELS for k in _fields(p))


def unpack(arrays):
    if set(arrays) != set(keys()):
        raise ValueError("Missing P79 panels or fields")
    panels = {}
    for panel in prior.PANELS:
        values = {k: arrays[f"{panel}__{k}"] for k in _fields(panel)}
        audit = {k: values.pop(k) for k in capture.SCHEMA}
        legacy = {k: values.pop("base_" + k) for k in capture.frozen.SCHEMA}
        capture.aligned(audit, legacy)
        panels[panel] = audit, legacy, values
    return panels


def hashes(arrays):
    result = {}
    for panel, group in unpack(arrays).items():
        table = capture.transfer_table(*group) if panel == "P59" else capture.paired_table(*group)
        result[panel] = {k: fingerprint(v) for k, v in table.items()}
    return result


def frozen_replay(arrays):
    packed = {}
    for name, (_, legacy, alignment) in unpack(arrays).items():
        packed.update({f"{name}__{key}": v for key, v in (legacy | alignment).items()})
    reference = committed(prior.PRED)
    if (
        reference["fit"] != sha(prior.FIT) or reference["source"] != sha(prior.SOURCE)
        or reference["arrays"] != fingerprint(packed)
    ):
        raise ValueError("P76 aggregate prediction binding changed")
    return sha(prior.PRED)


def _predict():
    from scripts import v6_update_choice_run as previous
    from scripts import v6_update_transfer as transfer

    start = time.perf_counter()
    registration = preflight()
    binding = registration | {"fit": sha(FIT)}
    parents = prior._parents()
    identity = prior._identity(parents)
    state = _load(registration, parents)
    original = fingerprint(state.weights)
    encoder = nli.Encoder()
    audits, profiles, packed = {}, {}, {}

    def requests(panel):
        return transfer.panel.blind() if panel == "P59" else previous.inputs.data.blind(panel)

    before = time.perf_counter()
    with model.reader() as rows:
        ready = time.perf_counter()
        for panel in prior.PANELS:
            messages = requests(panel)
            timing = capture.profile(state, messages[0], rows=rows, encoder=encoder)
            begin = time.perf_counter()
            audits[panel] = capture.forecast(state, messages, rows=rows, encoder=encoder)
            profiles[panel] = timing | {"seconds": time.perf_counter() - begin, "requests": len(messages)}
            nli.rss()
        primary_cost = prior._cost(start, encoder)
        baseline_start = time.perf_counter()
        legacy_state, inherited = prior._load(prior.preflight())
        if prior._identity(inherited) != identity:
            raise ValueError("P79 and P76 inherited different acoustic or sentence state")
        p68, cue, _, rank = parents
        _, tables, earlier = previous._predictions(committed(previous.PRED))
        if set(tables) != set(prior.PAIRED):
            raise ValueError("Missing P68 reference panels")
        for panel in prior.PANELS:
            messages = requests(panel)
            legacy = capture.frozen.forecast(legacy_state, messages, p68=p68, rank=rank, rows=rows, encoder=encoder)
            audit = audits[panel]
            capture.aligned(audit, legacy)
            if panel == "P59":
                alignment = capture.frozen.transfer_alignment(legacy, messages, cue)
            else:
                alignment = capture.frozen.paired_alignment(legacy, earlier[panel], tables[panel])
            group = audit | {"base_" + k: v for k, v in legacy.items()} | alignment
            packed.update({f"{panel}__{k}": v for k, v in group.items()})
            nli.rss()
        baseline_seconds = time.perf_counter() - baseline_start
    forecasts = hashes(packed)
    replay = frozen_replay(packed)
    if (
        original != fingerprint(state.weights) or prior._identity(parents) != identity
        or preflight() != registration or sha(FIT) != binding["fit"]
    ):
        raise ValueError("Changed reader or source while sealing P79")
    prior._check_cost(primary_cost)
    return packed, {
        **binding, "forecasts": forecasts, "profiles": profiles, "reader_seconds": ready - before,
        "p76_replay": replay,
        "primary_cost": primary_cost, "baseline_seconds": baseline_seconds, "cost": prior._cost(start, encoder),
    }


def predict():
    _new(ARTIFACT, PRED, VERIFIED, SCORE)
    arrays, record = _predict()
    return prior._write(ARTIFACT, PRED, arrays, record)


def _sealed():
    registration = preflight()
    binding = registration | {"fit": sha(FIT)}
    _load(registration, prior._parents())
    arrays, prediction = prior._read(ARTIFACT, PRED, keys(), binding)
    prior._check_cost(prediction["primary_cost"])
    if hashes(arrays) != prediction["forecasts"] or frozen_replay(arrays) != prediction["p76_replay"]:
        raise ValueError("P79 forecast changed after sealing")
    return arrays, prediction


def _proof(prediction):
    return {"predictions": sha(PRED), **{k: prediction[k] for k in ("plan", "fit", "source", "arrays", "p76_replay")}}


def verify():
    _new(VERIFIED, SCORE)
    _, prediction = _sealed()
    repeat, record = _predict()
    prior._check_cost(record["cost"])
    proof = _proof(record | {"arrays": fingerprint(repeat)})
    if proof != _proof(prediction) or record["forecasts"] != prediction["forecasts"]:
        raise ValueError("P79 blind replay drift")
    write_once(VERIFIED, proof)
    return record


def verified():
    arrays, prediction = _sealed()
    proof = _proof(prediction)
    if VERIFIED.is_symlink() or not VERIFIED.is_file() or json.loads(VERIFIED.read_bytes()) != proof:
        raise ValueError("Missing P79 blind replay verification")
    return unpack(arrays), proof


def main(argv=None):
    cli = argparse.ArgumentParser()
    group = cli.add_mutually_exclusive_group(required=True)
    for stage in ("preflight", "fit", "predict", "verify", "score", "replay"):
        group.add_argument("--" + stage, dest="stage", action="store_const", const=stage)
    stage = cli.parse_args(argv).stage
    if stage in ("score", "replay"):
        from scripts import v6_apply_policy_score as scoring

        result = scoring.grade(save=stage == "score")
        print("P79", stage, digest(SCORE), result["checks"], "promotion", False)
    else:
        result = {"preflight": preflight, "fit": fit, "predict": predict, "verify": verify}[stage]()
        print("P79", stage, result["source"], result.get("cost"))


if __name__ == "__main__":
    main()
