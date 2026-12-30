from __future__ import annotations

import argparse
import json
import os
import sys
import time
from importlib import metadata
from pathlib import Path

if __name__ == "__main__":
    for env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[env] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np

from scripts import v6_scope_choice as model
from scripts import v6_scope_choice_capture as capture
from scripts import v6_scope_choice_fit as training
from scripts import v6_semantic_act_encoder as nli
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed, write_once


PLAN = Path("experiments/encoder_v6/scope_choice_plan.json")
SOURCE = PLAN.with_name("scope_choice_sources.json")
FIT = PLAN.with_name("scope_choice_fit.json")
PRED = PLAN.with_name("scope_choice_predictions.json")
SCORE = PLAN.with_name("scope_choice_score.json")
WORK = Path("out/encoder_v6/scope_choice")
WEIGHTS = WORK / "state.npz"
ARTIFACT = WORK / "predictions.npz"
VERIFIED = WORK / "verified.json"
PROTOCOL = "e49a731f44d00e164e4c83a9efd62ecae6b98bdab9f2a8df03cdedafb1a1b97d"
PAIRED = ("p45", "novel")
PANELS = (*PAIRED, "P59")
CUES = ("matched", "shuffled", "small", "wide", "binary", "eight", "neutral", "uncertain")
FIT_KEYS = ("weights", "out_of_fold")


def preflight():
    if sha(PLAN) != PROTOCOL:
        raise ValueError("Changed P76 registration")
    plan, lock = committed(PLAN), committed(SOURCE)
    if (
        lock["study"] != "P76" or lock["plan"] != PROTOCOL or set(lock["sources"]) != set(plan["source"])
        or plan["promotion"] or plan["deployment"] or plan["evaluation"]["held_selection"]
        or plan["selectors"] != list(model.SELECTORS) or plan["evaluation"]["panels"] != list(PANELS)
        or plan["fitting"]["augmented"] != training.ADDED or plan["fitting"]["seed"] != training.SEED
        or plan["ancestry"]["encoder_protocol"] != nli.PROTOCOL
        or sha(nli.PLAN.relative_to(nli.PROJECT)) != nli.PROTOCOL or plan["runtime"]["limit_bytes"] != nli.LIMIT
    ):
        raise ValueError("Invalid protocol or source lock")
    for name, expected in (plan["pins"] | lock["sources"]).items():
        path = Path(name)
        if path.resolve() != path.absolute() or sha(path) != expected:
            raise ValueError(f"Changed P76 dependency {name}")
    return {"study": "P76", "plan": PROTOCOL, "source": sha(SOURCE)}


def _environment():
    for package in ("onnxruntime", "onnxruntime-silicon", "onnxruntime-gpu"):
        try:
            runtime = [package, metadata.version(package)]
            break
        except metadata.PackageNotFoundError:
            continue
    else:
        raise RuntimeError("Missing local ONNX Runtime")
    return {
        "python": sys.version, "numpy": np.__version__, "tokenizers": metadata.version("tokenizers"),
        "onnx": runtime, "encoder": nli.PROTOCOL,
    }


def _parents():
    from scripts import v6_update_choice_run as previous

    _, primary, cue, lexical, rank = previous._fit(committed(previous.FIT))
    return primary, cue, lexical.base, rank


def _identity(parents):
    from scripts.v6_tone_memory_fit import fingerprint

    p68, cue, lexical, rank = parents
    return {
        "semantic": fingerprint(p68.base), "lexical": fingerprint(lexical),
        "cue": fingerprint(cue), "baseline": fingerprint({"p68": p68.weights, "p58": rank}),
    }


def _cost(start, encoder):
    return {"seconds": time.perf_counter() - start, "peak_rss_bytes": nli.rss(), "encoder": encoder.stats()}


def _check_cost(cost):
    encoder = cost["encoder"]
    if (
        not 0 < cost["seconds"] < float("inf") or not 0 < cost["peak_rss_bytes"] <= nli.LIMIT
        or any(type(v) is not int or v <= 0 for v in encoder.values())
        or encoder["pairs"] != 3 * encoder["batches"]
    ):
        raise ValueError("Incomplete cost accounting")


def _write(artifact, receipt, arrays, record):
    from scripts import v6_tone_memory_fit as store

    _check_cost(record["cost"])
    value = record | {"arrays": store.fingerprint(arrays)}
    if len(json.dumps(value, allow_nan=False, separators=(",", ":")).encode()) >= 65536:
        raise ValueError("Oversize aggregate receipt")
    store.save_once(artifact, arrays, value)
    frozen, check, code = store.saved(artifact, tuple(arrays))
    if check != value or store.fingerprint(frozen) != value["arrays"]:
        raise ValueError("Private artifact did not round trip")
    result = value | {"sha": code}
    write_once(receipt, result)
    return result


def _read(artifact, receipt, keys, binding):
    from scripts import v6_tone_memory_fit as store

    expected = committed(receipt)
    arrays, record, code = store.saved(artifact, keys, expected["sha"])
    if (
        record | {"sha": code} != expected or store.fingerprint(arrays) != expected["arrays"]
        or any(expected[k] != v for k, v in binding.items())
    ):
        raise ValueError("Different P76 artifact or lineage")
    _check_cost(record["cost"])
    return arrays, expected


def fit():
    from scripts.v6_factor_choice_run import _new

    start = time.perf_counter()
    _new(WEIGHTS, FIT, ARTIFACT, PRED, VERIFIED, SCORE)
    registration = preflight()
    environment = _environment()
    parents = _parents()
    original = _identity(parents)
    encoder = nli.Encoder()
    with model.reader() as rows:
        ready = time.perf_counter()
        arrays, report = training.learn(parents[0].base, parents[2], rows=rows, encoder=encoder)
    duration = time.perf_counter() - ready
    if _identity(parents) != original or preflight() != registration:
        raise ValueError("Training mutated inherited state or source")
    return _write(WEIGHTS, FIT, arrays, {
        **registration, "parents": original, "environment": environment, "diagnostic": report,
        "train_seconds": duration, "cost": _cost(start, encoder), "bytes": arrays["weights"].nbytes,
    })


def _load(registration):
    parents = _parents()
    binding = registration | {"parents": _identity(parents), "environment": _environment()}
    arrays, expected = _read(WEIGHTS, FIT, FIT_KEYS, binding)
    oof = arrays["out_of_fold"]
    if (
        oof.shape != (training.ADDED, len(model.HEADS)) or oof.dtype != np.int64 or (oof < -1).any()
        or (oof >= 3).any() or expected["bytes"] != arrays["weights"].nbytes
        or not 0 < expected["train_seconds"] <= expected["cost"]["seconds"]
    ):
        raise ValueError("Invalid fit receipt")
    state = model.State(parents[0].base, parents[2], arrays["weights"])
    model.validate(state)
    return state, parents


def load():
    return _load(preflight())[0]


def _fields(panel):
    alignment = ("topic", *CUES) if panel == "P59" else ("prompt", "posterior", "available")
    return (*capture.SCHEMA, *alignment)


def unpack(packed):
    expected = {f"{panel}__{k}" for panel in PANELS for k in _fields(panel)}
    if set(packed) != expected:
        raise ValueError("Incomplete P76 panels or extra fields")
    result = {}
    for panel in PANELS:
        data = {k: packed[f"{panel}__{k}"] for k in _fields(panel)}
        audit = {k: data.pop(k) for k in capture.SCHEMA}
        capture.validate(audit)
        result[panel] = audit, data
    return result


def _forecast_hashes(packed):
    from scripts.v6_tone_memory_fit import fingerprint

    hashes = {}
    for panel, (audit, alignment) in unpack(packed).items():
        table = capture.transfer_table(audit, alignment) if panel == "P59" else capture.paired_table(audit, alignment)
        hashes[panel] = {k: fingerprint(v) for k, v in table.items()}
    return hashes


def _predict():
    from scripts import v6_update_choice_run as previous
    from scripts import v6_update_transfer as transfer
    from scripts.v6_tone_memory_fit import fingerprint

    start = time.perf_counter()
    registration = preflight()
    binding = registration | {"fit": sha(FIT)}
    state, parents = _load(registration)
    identity = _identity(parents)
    weights = fingerprint({"weights": state.weights})
    p68, cue, _, rank = parents
    _, prior, inherited = previous._predictions(committed(previous.PRED))
    if set(prior) != set(PAIRED):
        raise ValueError("Missing paired benchmark")
    encoder = nli.Encoder()
    packed, profiles = {}, {}
    before = time.perf_counter()
    with model.reader() as rows:
        ready = time.perf_counter()
        for panel in PANELS:
            messages = transfer.panel.blind() if panel == "P59" else previous.inputs.data.blind(panel)
            profiles[panel] = capture.profile(state, messages[0], rows=rows, encoder=encoder)
            begin = time.perf_counter()
            audit = capture.forecast(state, messages, p68=p68, rank=rank, rows=rows, encoder=encoder)
            profiles[panel].update({"seconds": time.perf_counter() - begin, "requests": len(messages)})
            if panel == "P59":
                alignment = capture.transfer_alignment(audit, messages, cue)
            else:
                alignment = capture.paired_alignment(audit, inherited[panel], prior[panel])
            packed.update({f"{panel}__{k}": v for k, v in (audit | alignment).items()})
    hashes = _forecast_hashes(packed)
    if (
        _identity(parents) != identity or weights != fingerprint({"weights": state.weights})
        or preflight() != registration or sha(FIT) != binding["fit"]
    ):
        raise ValueError("Forecasting changed the source or inherited state")
    return packed, {
        **binding, "forecasts": hashes, "cost": _cost(start, encoder),
        "reader_seconds": ready - before, "profiles": profiles,
    }


def predict():
    from scripts.v6_factor_choice_run import _new

    _new(ARTIFACT, PRED, VERIFIED, SCORE)
    arrays, record = _predict()
    return _write(ARTIFACT, PRED, arrays, record)


def _sealed():
    binding = preflight() | {"fit": sha(FIT)}
    keys = [f"{panel}__{k}" for panel in PANELS for k in _fields(panel)]
    arrays, prediction = _read(ARTIFACT, PRED, keys, binding)
    if _forecast_hashes(arrays) != prediction["forecasts"]:
        raise ValueError("P76 margins changed after sealing")
    return arrays, prediction


def _proof(prediction):
    return {"predictions": sha(PRED), "source": prediction["source"], "arrays": prediction["arrays"]}


def verify():
    from scripts.v6_tone_memory_fit import fingerprint

    _, prediction = _sealed()
    repeat, record = _predict()
    if fingerprint(repeat) != prediction["arrays"] or record["forecasts"] != prediction["forecasts"]:
        raise ValueError("Blind P76 replay drift")
    write_once(VERIFIED, _proof(prediction))
    return record


def verified():
    arrays, prediction = _sealed()
    proof = _proof(prediction)
    if VERIFIED.is_symlink() or json.loads(VERIFIED.read_bytes()) != proof:
        raise ValueError("Missing blind replay verification")
    return unpack(arrays), proof


def main(argv=None):
    cli = argparse.ArgumentParser()
    group = cli.add_mutually_exclusive_group(required=True)
    for stage in ("preflight", "fit", "predict", "verify", "score", "replay"):
        group.add_argument("--" + stage, dest="stage", action="store_const", const=stage)
    stage = cli.parse_args(argv).stage
    if stage in {"score", "replay"}:
        from scripts import v6_scope_choice_score as evaluation

        result = evaluation.grade(save=stage == "score")
        print("P76", stage, digest(SCORE), result["checks"], "promotion", False)
    else:
        result = {"preflight": preflight, "fit": fit, "predict": predict, "verify": verify}[stage]()
        print("P76", stage, result["source"], result.get("cost"))


if __name__ == "__main__":
    main()
