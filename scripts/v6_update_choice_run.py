from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

from scripts import v6_acts_cue as audio
from scripts import v6_contrast_choice_run as parent
from scripts import v6_factor_choice_capture as controls
from scripts import v6_factor_choice_run as stages
from scripts import v6_tone_memory_capture as p49
from scripts import v6_tone_memory_fit as store
from scripts import v6_tone_memory_inputs as inputs
from scripts import v6_update_choice as model
from scripts import v6_update_choice_capture as capture
from scripts import v6_update_choice_fit as training
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed, write_once


PLAN = parent.PLAN.with_name("update_choice_plan.json")
FIT = PLAN.with_name("update_choice_fit.json")
PRED = PLAN.with_name("update_choice_predictions.json")
WORK = inputs.ROOT / "update_choice"
WEIGHTS = WORK / "state.npz"
ARTIFACT = WORK / "predictions.npz"
FILES = (PLAN, *(Path(f"scripts/v6_update_choice{s}.py") for s in ("", "_fit", "_capture", "_run", "_score")))
KEYS = ("primary", "lexical")


def signature():
    sources = {str(path): sha(path) for path in FILES}
    if (
        sources[str(PLAN)] != "c57d5828d4f46de4647a0f844ddc85396634284951f32cec33570db50496227e"
        or any(sha(Path(k)) != v for k, v in committed(PLAN)["pins"].items())
        or parent.signature() != committed(parent.FIT)["source"]
    ):
        raise ValueError("Changed P68 registration or frozen reader")
    return sources


def _binding(receipt, arrays):
    return {
        "study": "P68", "parent": receipt["state"], "cue": receipt["cue"],
        "state": store.fingerprint(arrays), "bytes": sum(v.nbytes for v in arrays.values()),
        "training_texts": 640, "histories": 320, "shared_support": 64, "switched_support": 256,
        "gates": list(model.GATES), "shuffle_seed": 68031,
    }


def _fit(expected):
    source = signature()
    receipt, primary, cue, lexical, rank = parent._fit(committed(parent.FIT))
    arrays, record, value = store.saved(WEIGHTS, KEYS, None if expected is None else expected["sha"])
    stages._validate_cost(record)
    result = record | {"sha": value}
    if (
        (expected is not None and result != expected) or record["source"] != source
        or any(record[k] != v for k, v in _binding(receipt, arrays).items())
        or not 0 < record["training_seconds"] <= record["seconds"]
    ):
        raise ValueError("Different P68 training or parent state")
    semantic = model.State(primary, arrays["primary"])
    words = model.State(lexical, arrays["lexical"])
    model.validate(semantic)
    model.validate(words)
    return result, semantic, cue, words, rank


def frozen_fit():
    return _fit(committed(FIT))[:3]


def train():
    stages._new(FIT, WEIGHTS, PRED, ARTIFACT)
    start = time.perf_counter()
    source = signature()
    receipt, primary, _, lexical, rank = parent._fit(committed(parent.FIT))
    before = time.perf_counter()
    text_hash = parent._text_hash(primary, lexical, rank)
    with model.reader() as rows:
        arrays = training.train(primary, lexical, rows)
    duration = time.perf_counter() - before
    if signature() != source or parent._text_hash(primary, lexical, rank) != text_hash:
        raise ValueError("Training dependencies changed")
    record = {
        **_binding(receipt, arrays), "source": source, "training_seconds": duration, **stages._cost(start),
    }
    store.save_once(WEIGHTS, arrays, record)
    return record


def seal():
    stages._new(FIT, PRED, ARTIFACT)
    result = _fit(None)[0]
    write_once(FIT, result)
    return result


def _pred_binding(panels, arrays, original):
    return {
        "study": "P68", "fit": sha(FIT), "arrays": store.fingerprint(arrays),
        "available": controls.summary(panels), "selectors": list(capture.SELECTORS),
        "p61_replay": original["arrays"],
        "p61_matched": {p: store.fingerprint(table["p61_matched"]) for p, table in panels.items()},
        **{k: original[k] for k in ("held_bank", "held_coverage", "joins", "posterior", "p58_replay")},
    }


def _replay(start):
    registered = committed(FIT)
    receipt, primary, cue, lexical, rank = _fit(registered)
    text_hash = parent._text_hash(primary.base, lexical.base, rank)
    original = committed(parent.PRED)
    bank = inputs.load_bank("cremad")
    if (
        bank.inventory.split != "cremad" or bank.coverage() != original["held_coverage"]
        or store.bank_hash(bank) != original["held_bank"]
    ):
        raise ValueError("Changed recording bank")
    delivery = controls._audio(bank, lambda x: audio.predict(cue, x))
    if store.fingerprint({k: delivery[k][0] for k in controls.VIEWS}) != original["posterior"]:
        raise ValueError("Different P57A posterior")
    panels, audits, earlier, evidence = {}, {}, {}, {}
    before = time.perf_counter()
    with model.reader() as rows:
        ready = time.perf_counter()
        for name in p49.PANELS:
            join = p49._join(bank, name)
            if store.fingerprint(join) != original["joins"][name]:
                raise ValueError("Different recording join")
            prompts = inputs.data.blind(name)
            earlier[name], evidence[name] = parent.capture.replay(
                primary.base, lexical.base, rank, prompts, join, delivery, rows,
            )
            panels[name], audits[name] = capture.replay(
                primary, lexical, prompts, join, delivery, rows, earlier[name], evidence[name],
            )
    duration = time.perf_counter() - ready
    packed = capture.flatten(panels, audits)
    if (
        store.fingerprint(parent.capture.flatten(earlier, evidence)) != original["arrays"]
        or parent._text_hash(primary.base, lexical.base, rank) != text_hash
        or store.fingerprint({"primary": primary.weights, "lexical": lexical.weights}) != receipt["state"]
        or store.fingerprint(cue) != receipt["cue"] or store.bank_hash(bank) != original["held_bank"]
        or signature() != receipt["source"] or committed(FIT) != registered
    ):
        raise ValueError("P61 replay or capture dependencies changed")
    record = {
        **_pred_binding(capture.unpack(packed)[0], packed, original), "source": receipt["source"],
        "reader_seconds": ready - before, "replay_seconds": duration, **stages._cost(start),
    }
    return packed, record


def _predictions(expected):
    packed, record, value = store.saved(ARTIFACT, capture.KEYS, expected["sha"])
    panels, audits = capture.unpack(packed)
    prior = committed(parent.PRED)
    stages._validate_cost(record)
    if (
        record | {"sha": value} != expected or record["source"] != signature()
        or any(record[k] != v for k, v in _pred_binding(panels, packed, prior).items())
        or any(record["available"][p][a] != n for p, arms in prior["available"].items() for a, n in arms.items())
        or any(store.fingerprint(table["p58_matched"]) != prior["p58_replay"][p] for p, table in panels.items())
        or min(record["reader_seconds"], record["replay_seconds"]) <= 0
        or record["reader_seconds"] + record["replay_seconds"] > record["seconds"]
    ):
        raise ValueError("Invalid P68 blind seal")
    return expected, panels, audits


def frozen_predictions():
    frozen_fit()
    return _predictions(committed(PRED))


def predict():
    stages._new(PRED, ARTIFACT)
    arrays, record = _replay(time.perf_counter())
    store.save_once(ARTIFACT, arrays, record)
    result = _predictions(record | {"sha": digest(ARTIFACT)})[0]
    write_once(PRED, result)
    return result


def verify():
    start = time.perf_counter()
    expected, _, _ = _predictions(committed(PRED))
    _, replay = _replay(start)
    incidental = {"seconds", "peak_rss_bytes", "reader_seconds", "replay_seconds", "sha"}
    if {k: v for k, v in expected.items() if k not in incidental} != {
        k: v for k, v in replay.items() if k not in incidental
    }:
        raise ValueError("P68 replay drift")
    return replay


def main(argv=None):
    cli = argparse.ArgumentParser()
    stage = cli.add_mutually_exclusive_group(required=True)
    for label, command in (("fit", train), ("seal", seal), ("predict", predict), ("verify", verify)):
        stage.add_argument("--" + label, action="store_const", const=command, dest="command")
    record = cli.parse_args(argv).command()
    print("P68", record.get("arrays", record.get("state")), record["seconds"], record["peak_rss_bytes"])


if __name__ == "__main__":
    main()
