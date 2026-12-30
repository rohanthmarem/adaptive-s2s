from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np

from scripts import v6_acts_cue as audio
from scripts import v6_factor_choice_capture as capture
from scripts import v6_factor_choice_run as parent
from scripts import v6_local_choice as model
from scripts import v6_local_choice_fit as training
from scripts import v6_tone_memory_capture as p49
from scripts import v6_tone_memory_fit as store
from scripts import v6_tone_memory_inputs as inputs
from scripts.v6_cache import digest
from scripts.v6_local_choice_rows import PLAN
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed, write_once


FIT = PLAN.with_name("local_choice_fit.json")
PRED = PLAN.with_name("local_choice_predictions.json")
CUE = PLAN.with_name("acts_cue_score.json")
WORK = inputs.ROOT / "local_choice"
WEIGHTS = WORK / "state.npz"
ARTIFACT = WORK / "predictions.npz"
SOURCES = (PLAN, *(Path(f"scripts/v6_local_choice{s}.py") for s in ("", "_rows", "_fit", "_run", "_score")))
KEYS = tuple(f"{prefix}__{key}" for prefix in ("primary", "lexical") for key in model.LAYOUT)
EXTRA = ("no_request", "no_binding", "lexical")
FIELDS = {
    f"{panel}__{arm}__{key}": (panel, arm, key)
    for panel in p49.PANELS for arm in (*capture.ARMS, *EXTRA) for key in p49.FIELDS
}


def signature():
    sources = {str(path): sha(path) for path in SOURCES}
    if (
        sources[str(PLAN)] != "d84a8b5f93d65a927ce61fba13b034f25777fd191d069ef794eb58b58377ed27"
        or any(sha(Path(path)) != pin for path, pin in committed(PLAN)["pins"].items())
        or parent.signature() != committed(parent.FIT)["source"]
    ):
        raise ValueError("Changed P58 registration or prior experiment")
    return sources


def _bundle(primary, lexical):
    return {
        f"{prefix}__{key}": x
        for prefix, state in (("primary", primary), ("lexical", lexical)) for key, x in state.items()
    }


def _fit(expected):
    source = signature()
    arrays, record, value = store.saved(WEIGHTS, KEYS, None if expected is None else expected["sha"])
    result = record | {"sha": value}
    _, _, cue = parent.frozen_fit()
    parent._validate_cost(record)
    if (
        (expected is not None and result != expected)
        or record["study"] != "P58" or record["source"] != source or record["training_texts"] != 640
        or record["state"] != store.fingerprint(arrays) or record["cue"] != store.fingerprint(cue)
        or record["cue"] != committed(CUE)["state"] or record["parent"] != sha(parent.FIT)
        or record["bytes"] != sum(x.nbytes for x in arrays.values())
        or not 0 < record["text_seconds"] <= record["seconds"]
    ):
        raise ValueError("Invalid P58 fit")
    primary, lexical = (
        {k: arrays[f"{prefix}__{k}"] for k in model.LAYOUT} for prefix in ("primary", "lexical")
    )
    model.validate(primary)
    model.validate(lexical)
    if lexical["projection"][:model.WIDTH].any() or not primary["projection"][:model.WIDTH].any():
        raise ValueError("Missing Qwen or contaminated lexical control")
    return result, primary, cue, lexical


def frozen_fit():
    return _fit(committed(FIT))[:3]


def train():
    parent._new(FIT, WEIGHTS, PRED, ARTIFACT)
    start = time.perf_counter()
    source = signature()
    _, _, cue = parent.frozen_fit()
    if store.fingerprint(cue) != committed(CUE)["state"]:
        raise ValueError("Unregistered P57A cue")
    pairs = training.development()
    before = time.perf_counter()
    with model.reader() as rows:
        primary = training.fit(pairs, rows=rows)
    lexical = training.fit(pairs, rows=None)
    duration = time.perf_counter() - before
    arrays = _bundle(primary, lexical)
    if signature() != source:
        raise ValueError("Changed P58 sources during training")
    record = {
        "study": "P58", "source": source, "training_texts": len(pairs),
        "parent": sha(parent.FIT), "cue": store.fingerprint(cue), "state": store.fingerprint(arrays),
        "bytes": sum(x.nbytes for x in arrays.values()), "text_seconds": duration, **parent._cost(start),
    }
    store.save_once(WEIGHTS, arrays, record)
    return record


def seal():
    parent._new(FIT, PRED, ARTIFACT)
    result = _fit(None)[0]
    write_once(FIT, result)
    return result


def _scatter(primary, lexical, requests, join, delivery, rows):
    endpoints = []
    for messages in requests:
        outputs = model.variants(primary, messages, rows=rows)
        outputs["lexical"] = model.endpoints(lexical, messages, rows=None)
        endpoints.append(outputs)
    policies = {k: np.stack([item[k] for item in endpoints]) for k in (*model.VARIANTS, "lexical")}
    inherited = {k: policies[k] for k in capture.choice.MODELS}
    table = capture.scatter(inherited, join, delivery)
    for key in EXTRA:
        table[key] = capture.scatter(inherited | {"direct": policies[key]}, join, delivery)["direct"]
    return table


def _unpack(arrays):
    if set(arrays) != set(FIELDS):
        raise ValueError("Incomplete P58 capture")
    panels = capture.unpack({key: arrays[key] for key in capture.FIELDS})
    for name, table in panels.items():
        mask = table["matched"]["available"]
        for arm in EXTRA:
            m, ok = (arrays[f"{name}__{arm}__{k}"] for k in ("margins", "available"))
            if (
                m.dtype != np.float32 or m.shape != (1, *mask.shape) or not np.isfinite(m).all()
                or ok.dtype != np.bool_ or not np.array_equal(ok, mask) or m[:, ~ok].any()
                or (arm == "no_binding" and not np.array_equal(m[..., 0], m[..., 1]))
            ):
                raise ValueError("Changed action control or availability")
            table[arm] = {"margins": m, "available": ok}
    return panels


def _replay(start):
    receipt, primary, cue, lexical = _fit(committed(FIT))
    fit_sha = sha(FIT)
    original = committed(parent.PRED)
    bank = inputs.load_bank("cremad")
    if (
        bank.inventory.split != "cremad" or bank.coverage() != original["held_coverage"]
        or store.bank_hash(bank) != original["held_bank"]
    ):
        raise ValueError("Different P57 bank")
    delivery = capture._audio(bank, lambda x: audio.predict(cue, x))
    posterior = store.fingerprint({k: delivery[k][0] for k in capture.VIEWS})
    if posterior != committed(CUE)["posterior"]:
        raise ValueError("Different P57A cue posterior")
    panels, joins = {}, {}
    before = time.perf_counter()
    with model.reader() as rows:
        ready = time.perf_counter()
        for name in p49.PANELS:
            join = p49._join(bank, name)
            joins[name] = store.fingerprint(join)
            if joins[name] != original["joins"][name]:
                raise ValueError("Unregistered text or audio coordinates")
            panels[name] = _scatter(primary, lexical, inputs.data.blind(name), join, delivery, rows)
    elapsed = time.perf_counter() - ready
    arrays = {key: panels[p][arm][field] for key, (p, arm, field) in FIELDS.items()}
    if (
        signature() != receipt["source"] or sha(FIT) != fit_sha or store.bank_hash(bank) != original["held_bank"]
        or store.fingerprint(_bundle(primary, lexical)) != receipt["state"]
        or store.fingerprint(cue) != receipt["cue"]
    ):
        raise ValueError("State or data changed during capture")
    record = {
        "study": "P58", "source": receipt["source"], "fit": fit_sha, "posterior": posterior,
        "held_bank": original["held_bank"], "held_coverage": bank.coverage(), "joins": joins,
        "arrays": store.fingerprint(arrays), "available": capture.summary(_unpack(arrays)),
        "reader_seconds": ready - before, "replay_seconds": elapsed, **parent._cost(start),
    }
    return arrays, record


def _predictions(expected):
    arrays, record, value = store.saved(ARTIFACT, FIELDS, expected["sha"])
    panels = _unpack(arrays)
    original = committed(parent.PRED)
    parent._validate_cost(record)
    if (
        record | {"sha": value} != expected or record["source"] != signature() or record["study"] != "P58"
        or record["fit"] != sha(FIT) or record["arrays"] != store.fingerprint(arrays)
        or record["posterior"] != committed(CUE)["posterior"] or record["available"] != capture.summary(panels)
        or any(original[k] != record[k] for k in ("held_bank", "held_coverage", "joins"))
        or any(record["available"][p][a] != original["available"][p][a] for p in p49.PANELS for a in capture.ARMS)
        or min(record["reader_seconds"], record["replay_seconds"]) <= 0
        or record["reader_seconds"] + record["replay_seconds"] > record["seconds"]
    ):
        raise ValueError("Invalid P58 blind seal")
    return expected, panels


def frozen_predictions():
    frozen_fit()
    return _predictions(committed(PRED))


def predict():
    parent._new(PRED, ARTIFACT)
    arrays, record = _replay(time.perf_counter())
    store.save_once(ARTIFACT, arrays, record)
    result = _predictions(record | {"sha": digest(ARTIFACT)})[0]
    write_once(PRED, result)
    return result


def verify():
    start = time.perf_counter()
    expected, _ = _predictions(committed(PRED))
    _, replay = _replay(start)
    if any(expected[k] != v for k, v in replay.items() if k not in {
        "reader_seconds", "replay_seconds", "seconds", "peak_rss_bytes",
    }):
        raise ValueError("P58 independent replay differs from seal")
    return replay


def main(argv=None):
    cli = argparse.ArgumentParser()
    stage = cli.add_mutually_exclusive_group(required=True)
    for label, command in (("fit", train), ("seal", seal), ("predict", predict), ("verify", verify)):
        stage.add_argument("--" + label, action="store_const", const=command, dest="command")
    record = cli.parse_args(argv).command()
    print("P58", record.get("arrays", record.get("state")), record["seconds"], record["peak_rss_bytes"])


if __name__ == "__main__":
    main()
