from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
if __name__ == "__main__":
    for variable in THREADS:
        os.environ[variable] = "1"

import numpy as np

from scripts import v6_factor_choice as choice
from scripts import v6_factor_choice_capture as capture
from scripts import v6_tone_memory_capture as p49
from scripts import v6_tone_memory_fit as fit
from scripts import v6_tone_memory_inputs as inputs
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed, write_once


PLAN = fit.PLAN.with_name("factor_choice_plan.json")
CUE_PLAN = PLAN.with_name("acts_cue_plan.json")
FIT = PLAN.with_name("factor_choice_fit.json")
PRED = PLAN.with_name("factor_choice_predictions.json")
WORK = inputs.ROOT / "factor_choice"
WEIGHTS = WORK / "state.npz"
ARTIFACT = WORK / "predictions.npz"
FILES = (
    PLAN, CUE_PLAN, Path("scripts/v6_acts_cue.py"), Path("scripts/v6_factor_choice.py"),
    Path("scripts/v6_factor_choice_capture.py"), Path("scripts/v6_factor_choice_run.py"),
    Path("scripts/v6_factor_choice_score.py"),
)
SPEC = json.loads(PLAN.read_bytes())


def signature():
    sources = {str(path): sha(path) for path in FILES}
    if (
        sources[str(PLAN)] != "8fc941063135f014fbd16ae4a7aa1a06a74212b72013e9ea4bbcfca94b350abd"
        or sources[str(CUE_PLAN)] != "eea69343c76579689645afa5cfb96f2cd9bba668f01fc0b6006184ea2e341889"
        or committed(PLAN) != SPEC
        or any(sha(Path(path)) != pin for path, pin in SPEC["parent_pins"].items())
    ):
        raise ValueError("P57 registration or P49 parent changed")
    return sources


def _cost(start):
    return {
        "seconds": time.perf_counter() - start, "peak_rss_bytes": fit.rss(), "numpy": np.__version__,
    }


def _validate_cost(record):
    if (
        not 0 < record["seconds"] < math.inf or type(record["peak_rss_bytes"]) is not int
        or record["peak_rss_bytes"] <= 0 or record["numpy"] != np.__version__
    ):
        raise ValueError("Invalid cost or changed NumPy environment")


def _new(*paths):
    if any(p.resolve() != p.absolute() or p.exists() or p.is_symlink() for p in paths):
        raise FileExistsError("Use only new regular artifacts for this stage")


def _training():
    return committed(fit.FIT)["binding"]["training"]


def _pack(training):
    pack = fit.exported()
    if fit.fingerprint(pack) != training["export_arrays"]:
        raise ValueError("Changed P49 text export")
    return pack


def _state_arrays(text, cue):
    if not cue or any(not isinstance(key, str) or not key or "/" in key for key in cue):
        raise ValueError("Invalid cue fields")
    return {f"text__{key}": x for key, x in text.items()} | {f"cue__{key}": x for key, x in cue.items()}


def _read_fit(receipt, source):
    from scripts import v6_acts_cue as audio

    names = receipt["cue_fields"]
    keys = [f"text__{key}" for key in choice.FIELDS] + [f"cue__{key}" for key in names]
    arrays, record, value = fit.saved(WEIGHTS, keys, receipt["sha"])
    text = {key: arrays[f"text__{key}"] for key in choice.FIELDS}
    cue = {key: arrays[f"cue__{key}"] for key in names}
    choice.validate(text)
    audio.validate(cue)
    _validate_cost(record)
    if (
        record | {"sha": value} != receipt or record["source"] != source
        or names != sorted(cue) or record["state"] != fit.fingerprint(arrays)
        or record["training"] != _training() or record["study"] != "P57"
        or record["bytes"] != sum(a.nbytes for a in arrays.values())
        or record["nuisance_rank"] != len(text["basis"])
        or not 0 < record["text_seconds"] + record["cue_seconds"] <= record["seconds"]
    ):
        raise ValueError("Unbound P57 development state")
    return receipt, text, cue


def frozen_fit():
    return _read_fit(committed(FIT), signature())


def train():
    from scripts import v6_acts_cue as audio

    _new(FIT, WEIGHTS)
    start = time.perf_counter()
    source, training = signature(), _training()
    hidden = _pack(training)["train"]
    bank = inputs.load_bank("development")
    join = inputs.local_join(bank, "train")
    if (
        bank.inventory.split != "development" or fit.bank_hash(bank) != training["bank"]
        or bank.coverage() != training["coverage"] or fit.fingerprint(join) != training["join"]
    ):
        raise ValueError("Different P49 development population")
    targets, counts, groups = choice.observations(join, len(hidden))
    if (
        counts.sum() != training["pairs"] or len(join["text"]) != training["rows"]
        or not np.array_equal(np.bincount(groups), np.full(16, 20))
    ):
        raise ValueError("Incomplete text observations")
    before = time.perf_counter()
    text = choice.fit(hidden, targets, counts, groups)
    text_seconds = time.perf_counter() - before
    before = time.perf_counter()
    cue = audio.fit(bank)
    cue_seconds = time.perf_counter() - before
    audio.validate(cue)
    arrays = _state_arrays(text, cue)
    if (
        signature() != source or fit.bank_hash(bank) != training["bank"]
        or fit.fingerprint(join) != training["join"]
    ):
        raise ValueError("Training dependencies changed")
    record = {
        "study": "P57", "source": source, "training": training,
        "actor_digest": inputs._identity(bank.inventory.actors), "cue_fields": sorted(cue),
        "state": fit.fingerprint(arrays), "text_seconds": text_seconds, "cue_seconds": cue_seconds,
        "nuisance_rank": len(text["basis"]), "bytes": sum(a.nbytes for a in arrays.values()),
        **_cost(start),
    }
    fit.save_once(WEIGHTS, arrays, record)
    receipt, _, _ = _read_fit(record | {"sha": digest(WEIGHTS)}, source)
    write_once(FIT, receipt)
    return receipt


def _read_predictions(receipt, source):
    arrays, record, value = fit.saved(ARTIFACT, capture.FIELDS, receipt["sha"])
    panels = capture.unpack(arrays)
    original = committed(p49.PRED)
    _validate_cost(record)
    if (
        record | {"sha": value} != receipt or record["study"] != "P57"
        or record["source"] != source or record["fit"] != sha(FIT)
        or record["arrays"] != fit.fingerprint(arrays)
        or record["available"] != capture.summary(panels)
        or any(record[k] != original[k] for k in ("held_bank", "held_coverage", "joins"))
        or not 0 < record["replay_seconds"] <= record["seconds"]
        or any(
            record["available"][p][arm] != original["panels"][p]["available"][parent]
            for p in p49.PANELS for arm, parent in (("matched", "absolute"), ("hard_cue", "hard"))
        )
    ):
        raise ValueError("Invalid P57 seal or a different P49 population")
    return receipt, panels


def frozen_predictions():
    receipt, _, _ = frozen_fit()
    return _read_predictions(committed(PRED), receipt["source"])


def predict():
    from scripts import v6_acts_cue as audio

    _new(PRED, ARTIFACT)
    start = time.perf_counter()
    receipt, text, cue = frozen_fit()
    source, fit_sha = receipt["source"], sha(FIT)
    training = receipt["training"]
    pack = _pack(training)
    dev = inputs.data.inventory(inputs._ordered("development", None), "development")
    held = inputs.load_bank("cremad")
    original = committed(p49.PRED)
    if (
        inputs._identity(dev.actors) != receipt["actor_digest"]
        or not set(dev.actors).isdisjoint(held.inventory.actors)
        or held.coverage() != original["held_coverage"] or fit.bank_hash(held) != original["held_bank"]
    ):
        raise ValueError("Actor leakage or different held bank")
    started = time.perf_counter()
    panels, joins = capture.replay(text, pack, held, lambda x: audio.predict(cue, x))
    replay_seconds = time.perf_counter() - started
    arrays = capture.flatten(panels)
    if (
        signature() != source or sha(FIT) != fit_sha or joins != original["joins"]
        or fit.fingerprint(_state_arrays(text, cue)) != receipt["state"]
        or fit.bank_hash(held) != original["held_bank"] or fit.fingerprint(pack) != training["export_arrays"]
    ):
        raise ValueError("Changed state, text, bank or joined coordinates")
    record = {
        "study": "P57", "source": source, "fit": fit_sha, "held_bank": original["held_bank"],
        "held_coverage": held.coverage(), "joins": joins, "arrays": fit.fingerprint(arrays),
        "available": capture.summary(panels), "replay_seconds": replay_seconds, **_cost(start),
    }
    fit.save_once(ARTIFACT, arrays, record)
    seal, _ = _read_predictions(record | {"sha": digest(ARTIFACT)}, source)
    write_once(PRED, seal)
    return seal


def main(argv=None):
    cli = argparse.ArgumentParser()
    stage = cli.add_mutually_exclusive_group(required=True)
    stage.add_argument("--fit", action="store_true")
    stage.add_argument("--predict", action="store_true")
    stage.add_argument("--verify", action="store_true")
    args = cli.parse_args(argv)
    result = train() if args.fit else predict() if args.predict else frozen_predictions()[0]
    print("P57", digest(FIT if args.fit else PRED), result["seconds"], result["peak_rss_bytes"])


if __name__ == "__main__":
    main()
