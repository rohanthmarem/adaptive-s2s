from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import scipy
import torch

from scripts import v6_crosswave_persian as direct
from scripts import v6_persian_fit as prior
from scripts.v6_prosem import committed as pin
from scripts.v6_rav_ratings_data import committed

teacher = prior.source
data = teacher.data
PLAN = direct.PLAN.with_name("crosswave_probe_plan.json")
PLAN_SHA = "7f772cc5c559a174d46dbb0caddfc837569599f5e919fd483e703f55deb255af"
CFG = json.loads(PLAN.read_bytes())
PRED = PLAN.with_name("crosswave_probe_predictions.json")
REPLAY = PLAN.with_name("crosswave_probe_replay.json")
RESULT = PLAN.with_name("crosswave_probe_test.json")
ROOT = Path("out/encoder_v6/crosswave_probe")
DIRECT = (direct.FEATURES, direct.PRED, direct.RESULT)
SOURCES = tuple(
    Path("scripts", f"v6_crosswave_probe{suffix}.py") for suffix in ("", "_bind", "_score")
)


def code():
    if pin(PLAN) != PLAN_SHA or committed(PLAN) != CFG:
        raise ValueError("Changed P67 registration")
    for name, expected in CFG["pins"].items():
        if pin(Path(name)) != expected:
            raise ValueError(f"Changed P67 dependency {name}")
    spec = teacher.protocol()
    arms = CFG["arms"]
    if (
        any(CFG[key] != spec[key] for key in ("preprocess", "fit", "protocols", "paper"))
        or CFG["endpoint"] != spec["endpoint"] | {"contrast": "cross_minus_gated"}
        or CFG["baselines"] != spec["arms"]
        or CFG["required_first"] != [p.stem for p in DIRECT]
        or tuple(CFG["inputs"]["views"]) != direct.VIEWS
        or tuple(arms["cross"]) != direct.VIEWS
        or tuple(arms["acoustic_only"]) != direct.audio.KEYS
        or arms["x15"] != ["x15"]
        or CFG["deploy"] is not False
        or data.N != 2998
    ):
        raise ValueError("Expected the matched Persian probe and frozen direct views")
    return {str(p): pin(p) for p in SOURCES}


def release():
    for path in DIRECT:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Freeze and commit {path.name} before P67")
    return {p.stem: pin(p) for p in DIRECT}


def prior_inputs(manifest):
    teacher.require_frozen()
    observations = committed(teacher.FEATURES)
    memory = committed(teacher.MEMORY)
    predictions = committed(teacher.PRED)
    inputs = prior.marker()
    if (
        predictions["inputs"] != inputs
        or predictions["folds"] != 168
        or predictions["fits"] != 504
        or inputs["order"] != manifest["inputs"]["order"]
        or observations["inputs"]["plan"] != inputs["protocol"]
        or observations["inputs"]["causal"] != pin(data.SPEECH)
        or observations["inputs"]["audio"] != pin(data.MANIFEST)
        or observations["inputs"]["checkpoint"] != teacher.CFG["source"]["teacher"]
        or observations["inputs"]["previous"] != pin(data.RESULT)
        or observations["inputs"]["code"] != pin(teacher.HERE)
        or observations["memory"] != pin(teacher.MEMORY)
        or observations["bitwise_replay"] != memory["reference_blocks"]
        or memory["parent"] != inputs["protocol"]
        or memory["transfer"] != observations["inputs"]["previous"]
        or observations["frames"] != 4 * manifest["ticks"] - data.N
        or len(observations["blocks"]) != len(manifest["blocks"])
        or len(set(observations["blocks"])) != len(manifest["blocks"])
    ):
        raise ValueError("Prior utterance, teacher or matched-probe lineage differs")
    return inputs


def check_shards(manifest, frozen):
    rows = frozen["shards"]
    lengths = np.zeros((len(manifest["blocks"]), 2), np.int64)
    offset = 0
    last = -1
    bounds = set()
    for item in rows:
        block, lo, hi, ticks = (item[k] for k in ("block", "lo", "hi", "ticks"))
        if (
            any(type(k) is not int for k in (block, lo, hi, ticks))
            or not 0 <= block < len(lengths)
            or block not in (last, last + 1)
            or not offset == lo < hi <= manifest["rows"]
            or not hi - lo <= ticks <= direct.audio.SHARD_TICKS
            or not direct.audio.pool.identifier(item["sha"])
        ):
            raise ValueError("Invalid direct observation boundaries")
        lengths[block] += (hi - lo, ticks)
        offset, last = hi, block
        bounds.add((lo, hi))
    if (
        offset != manifest["rows"]
        or len({r["sha"] for r in rows}) != len(rows)
        or lengths.tolist() != [[r["n"], r["ticks"]] for r in manifest["blocks"]]
        or int(lengths[:, 1].sum()) != manifest["ticks"]
    ):
        raise ValueError("Different Persian block order, duration or coverage")
    witnesses = set()
    for observed in frozen["replay"]:
        limits = observed["lo"], observed["hi"]
        if limits not in bounds or not observed["errors"]:
            raise ValueError("Bad direct replay location")
        bounds.remove(limits)
        for key, errors in observed["errors"].items():
            if not limits[0] <= int(key) < limits[1] or int(key) in witnesses:
                raise ValueError("Unmatched direct witness")
            witnesses.add(int(key))
            direct.audio.pool._structure(errors, direct.audio.KEYS)
            for name, record in errors.items():
                direct.audio.pool._structure(record, ("state", "mean", "std"))
                for item in record.values():
                    direct.audio.export._audit(item, name)
    if not witnesses:
        raise ValueError("No independent direct replay")


def verify_views(arrays, anchors, n):
    direct.audio.pool._structure(arrays, direct.VIEWS)
    for name, x in arrays.items():
        if name in direct.bank.SHARED:
            original = anchors[name]
            if (
                original.dtype != np.float32
                or x.dtype != np.float32
                or not np.array_equal(original.view("u4"), x.view("u4"))
            ):
                raise ValueError("Persian anchors differ at the byte level")
            width = original.shape[1]
        else:
            width = 2560
        direct.audio.pool._array(x, np.float32, (n, width))
        if name in direct.audio.KEYS and np.any(x[:, width // 2 :] < 0):
            raise ValueError("Negative XLS-R population deviation")
    return {k: data.fingerprint(arrays[k]) for k in direct.VIEWS}


def direct_scores(cfg, stamp, manifest, rows, score):
    previous = committed(data.RESULT)
    prediction = committed(direct.PRED)
    result = committed(direct.RESULT)
    earlier = committed(data.PRED)
    prior_sha = pin(data.RESULT)
    schedule = direct.schedule(manifest)
    expected = data.schedule(rows)
    inputs = {
        "features": pin(direct.FEATURES), "earlier": pin(data.PRED), "fit": stamp["fit"]
    }
    shape = [3, 4, 8, data.N, 8]
    metadata = {
        "plan": direct.PLAN_SHA, "predictions": pin(direct.PRED), "source": prior_sha,
        "main": cfg["primary"], "scope": cfg["scope"], "previous_overlap": data.N,
        "duplicates_dropped": manifest["excluded"], "scale_claim": False, "promote": False,
    }
    if (
        prior_sha != cfg["pins"][data.RESULT.name]
        or previous["code"] != pin(Path("scripts/v6_persian_score.py"))
        or previous["predictions"] != inputs["earlier"]
        or earlier["inputs"] != direct.listen.marker()
        or earlier["shape"] != shape
        or prediction["inputs"] != inputs
        or prediction["shape"] != shape
        or prediction["schedule"] != manifest["inputs"]["schedule"]
        or not direct.audio.pool.identifier(prediction["sha"])
        or set(expected) != set(schedule)
        or any(not np.array_equal(v, schedule[k]) for k, v in expected.items())
        or any(result[k] != v for k, v in metadata.items())
        or result["counts"] != cfg["score"]["support"]
        or result["full_indices"] != cfg["score"]["full_indices"]
        or set(result["models"]) != {"cross", *direct.BASELINES}
        or set(result["contrasts"]) != {k + ".self" for k in direct.BASELINES}
        or any(result["models"][k] != previous["models"][k] for k in direct.BASELINES)
        or any(result[k] != previous[k] for k in (
            "clips", "speakers", "order", "bootstrap_speakers", "resampled", "draw_hash"
        ))
    ):
        raise ValueError("Direct Persian transfer is missing or misaligned")
    archive, _ = direct.archive(direct.ROOT / "predictions", inputs, expected=prediction["sha"])
    if set(archive) != {"logits"}:
        raise ValueError("Unexpected prior transfer archive")
    values = {"cross": archive["logits"]}
    for name in direct.BASELINES:
        values[name] = direct.listen.read(name, earlier["inputs"], earlier["arrays"][name])
    for x in values.values():
        direct.listen.audit(x, schedule)
    if prediction["logits"] != {k: data.fingerprint(x) for k, x in values.items()}:
        raise ValueError("Changed direct transfer bytes")
    if score:
        y = np.array([row.label for row in rows], np.int32)
        if result != direct.metrics(values, y, schedule["actors"], previous) | metadata:
            raise ValueError("Committed direct transfer score did not reproduce")


def prepare(score=False):
    sealed = release()
    implementation = code()
    cfg, _, stamp = direct.contract()
    bank = direct.bank
    development = committed(bank.FEATURES)["inputs"]["pins"]
    aligned = bank.export.receipt(bank.DEV)
    if any(development.get(str(p)) != pin(p) for p in (aligned, *bank.SOURCES)):
        raise ValueError("Missing aligned development feature provenance")
    manifest, _ = direct.source()
    parts, rows, roster = teacher.causal.source()
    if roster != manifest or len(rows) != data.N:
        raise ValueError("Different direct and supervised observations")
    earlier = prior_inputs(manifest)
    direct_scores(cfg, stamp, manifest, rows, score)
    check_shards(manifest, committed(direct.FEATURES))
    arrays = direct.views(stamp, manifest)
    anchors, receipt = teacher.causal.collect("old", parts, roster, materialize=True)
    if receipt != committed(data.SPEECH)["groups"]["old"]:
        raise ValueError("Changed supervised probe anchors")
    hashes = verify_views(arrays, anchors, len(rows))
    if sealed != release() or code() != implementation:
        raise ValueError("Changed inputs during validation")
    return arrays, rows, {
        "protocol": PLAN_SHA,
        "implementation": implementation,
        "direct": sealed,
        "development": stamp["development"],
        "aligned": development[str(aligned)],
        "fit": stamp["fit"],
        "prior": earlier,
        "arrays": hashes,
        "runtime": {
            "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "torch": str(torch.__version__),
        },
    }
