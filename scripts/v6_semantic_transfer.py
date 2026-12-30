from __future__ import annotations

import argparse
import json
import os
import sys
from time import perf_counter

if __name__ == "__main__":
    for name in (
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        os.environ[name] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np

from scripts import v6_act_transfer as transfer
from scripts import v6_conditioned_act_data as language
from scripts import v6_natural_act_panel as natural
from scripts import v6_reasoning_acts_store as store
from scripts import v6_semantic_act as model
from scripts import v6_semantic_act_run as trained
from scripts.v6_reasoning_acts_inputs import digest, validate_probs

PLAN = store.PLAN.with_name("semantic_transfer_plan.json")
PLAN_SHA = "87a50db71f39b4f91655f7b93bc9230923701501b802d0fecf09c5fa93a07891"
ROOT = store.PRIVATE / "semantic_transfer"
SOURCES = (
    "scripts/v6_semantic_transfer.py",
    "scripts/v6_semantic_transfer_score.py",
    "tests/test_v6_semantic_transfer.py",
)
STAGES = ("predict", "score", "replay")
KEYS = ("scripts.v6_act_transfer_panel_key", "scripts.v6_natural_act_panel_key")


def reader_view(saved, name):
    prefix = name + "."
    return {
        "id": saved["id"],
        "text_id": saved["text_id"],
        **{k.removeprefix(prefix): v for k, v in saved.items() if k.startswith(prefix)},
    }


def forecast(rows, hashes, blind, state, encoder, batch):
    if any(name in sys.modules for name in KEYS):
        raise ValueError("Prediction must precede opening either key")
    if not np.array_equal(language.identities(rows), hashes) or len(
        set(map(bytes, hashes))
    ) != len(rows):
        raise ValueError("Changed or repeated text identity")
    ids = blind["id"]
    full, light = blind["full"], blind["light"]
    if (
        ids.shape != (len(full), 32)
        or ids.dtype != np.uint8
        or len(set(map(bytes, ids))) != len(ids)
    ):
        raise ValueError("Invalid recording identity")
    valid = full.any(axis=1)
    validate_probs(full, valid)
    validate_probs(light, valid)
    other = language.counterparts(rows)
    scored = {k: [] for k in model.ARMS}
    units = []
    start = perf_counter()
    for row in rows:
        tables = model.predict_all(state, row, encoder)
        if set(tables) != set(scored):
            raise ValueError("Missing reader or control")
        for name, table in tables.items():
            if table.dtype != np.float64 or table.shape != (3, 4):
                raise ValueError("Expected one complete act/action table")
            scored[name].append(table)
        units.append(len(model.views(row)[1][1]))
    features = perf_counter() - start
    result = {"id": ids, "text_id": hashes}
    for name, parts in scored.items():
        scores = np.stack(parts)
        decisions = transfer.routes(scores, full, light, other, batch)
        result[name + ".conditional"] = scores
        result.update({name + "." + k: v for k, v in decisions.items()})
    return result, {
        "empty_local": units.count(0),
        "max_local": max(units),
        "reader_seconds": features,
        "route_seconds": perf_counter() - start - features,
    }


def panels():
    original = language.held_texts()
    return {
        "original": (original, language.identities(original)),
        "transfer": (
            transfer.surface.public_prompts(),
            transfer.surface.prompt_hashes(),
        ),
        "natural": (natural.public_prompts(), natural.prompt_hashes()),
    }


def path(stage):
    return PLAN.with_name("semantic_transfer_" + stage + ".json")


def registration(stage):
    if store.committed(PLAN) != PLAN_SHA:
        raise ValueError("Transfer protocol changed")
    config = json.loads(PLAN.read_bytes())
    if {k: store.committed(store.PROJECT / k) for k in config["pins"]} != config[
        "pins"
    ]:
        raise ValueError("Changed reader, panel or prior protocol")
    if set(config["arms"]) != set(model.ARMS):
        raise ValueError("Unregistered reader")
    _, upstream, records, prior_plan, previous = transfer.inputs("replay")
    source = {k: store.committed(store.PROJECT / k) for k in SOURCES}
    binding = {"plan": PLAN_SHA, "source": source, "upstream": upstream, "receipts": {}}
    sealed = {}
    for earlier in STAGES[: STAGES.index(stage)]:
        target = path(earlier)
        stamp = store.committed(target)
        receipt = json.loads(target.read_bytes())
        if (
            receipt["binding"] != binding
            or receipt["stage"] != earlier
            or receipt["study"] != config["study"]
            or receipt["promotion"] is not False
            or receipt["deployment"] is not False
            or store.sha(target) != stamp
        ):
            raise ValueError("Changed prior stage")
        binding["receipts"][earlier] = stamp
        sealed[earlier] = receipt
    return config, binding, sealed, records, prior_plan, previous


def bank(name):
    return store.local(ROOT / (name + ".npz"))


def forecasts(config, binding, blind, earlier=None):
    if any(name in sys.modules for name in KEYS):
        raise ValueError("Do not predict in a process with an answer key")
    inputs = panels()
    if {k: len(v[0]) for k, v in inputs.items()} != config["panels"] or len(
        blind["id"]
    ) != config["counts"][0]:
        raise ValueError("Incomplete cross product")
    state = trained.load()
    encoder = model.Encoder()
    results = {}
    for name, (rows, hashes) in inputs.items():
        print("forecast", name, len(rows), flush=True)
        selected = binding | {"panel": name}
        encoder.clear()
        before = encoder.stats()
        arrays, stats = forecast(rows, hashes, blind, state, encoder, config["batch"])
        if any(
            set(reader_view(arrays, k))
            != {"id", "text_id", "conditional", *config["controls"]}
            for k in model.ARMS
        ):
            raise ValueError("Unregistered action route")
        if earlier is None and not bank(name).exists():
            store.save(bank(name), arrays, selected, {})
        previous = None if earlier is None else earlier["panels"][name]
        check, signature = store.load(
            bank(name), selected, None if previous is None else previous["sha"]
        )
        signature["choices"] = digest(arrays)
        if (
            digest(check) != signature["choices"]
            or previous is not None
            and any(previous[k] != v for k, v in signature.items())
        ):
            raise ValueError("Different blind decisions or archive")
        results[name] = (
            signature
            | stats
            | {
                "encoder": {
                    k: v - before[k]
                    for k, v in encoder.stats().items()
                    if k != "load_ns"
                },
                "crossed": [len(blind["id"]), len(rows)],
            }
        )
        del arrays, check
    return {
        "panels": results,
        "blind": True,
        "encoder_setup_ns": encoder.stats().get("load_ns", 0),
    }


def predictions(config, seal):
    if seal["blind"] is not True or set(seal["panels"]) != set(config["panels"]):
        raise ValueError("Incomplete blind seal")
    saved = {}
    for name, record in seal["panels"].items():
        item, _ = store.load(
            bank(name), seal["binding"] | {"panel": name}, record["sha"]
        )
        if digest(item) != record["choices"]:
            raise ValueError("Altered sealed choices")
        saved[name] = item
    return saved


def evaluate(stage, config, binding, sealed, records, plan, previous):
    prior = transfer.prior
    root = store.local(prior.legacy.ROOT)
    blind, proof, verified = prior.frozen(root, plan["pins"])
    if verified != previous["predict"]["P54C"]:
        raise ValueError("Changed recording posteriors")
    if stage == "predict":
        return forecasts(config, binding, blind)
    seal = sealed["predict"]
    if stage == "replay":
        forecasts(config, seal["binding"], blind, seal)
    saved = predictions(config, seal)
    from scripts import v6_semantic_transfer_score as grade

    _, data, _, _ = prior.references(root, plan, proof, blind)
    old = prior.load("predict", previous)
    key = records["predict"]
    prior_transfer, _ = store.load(
        transfer.ROOT / "predictions.npz", key["binding"], key["sha"]
    )
    result = grade.score(
        config,
        saved,
        data,
        old,
        prior_transfer,
        previous["score"]["results"],
        records["score"]["results"],
    )
    if stage == "score":
        return {"results": result}
    if result != sealed["score"]["results"]:
        raise ValueError("Different grades on replay")
    return {
        "reproduced": True,
        "choices": {k: digest(v) for k, v in saved.items()},
        "score": binding["receipts"]["score"],
    }


def run(stage):
    start = perf_counter()
    if any(os.environ.get(k) != "1" for k in transfer.prior.THREADS):
        raise ValueError("Require one CPU thread")
    target = store.local(ROOT / path(stage).name)
    if any(p.exists() or p.is_symlink() for p in (target, path(stage))):
        raise FileExistsError("Already published")
    setup = registration(stage)
    config, binding = setup[:2]
    output = evaluate(stage, *setup)
    if registration(stage) != setup:
        raise ValueError("Changed sources during transfer")
    peak = store.peak_bytes()
    if peak > config["memory_mib"] * 1024**2:
        raise MemoryError("Transfer RAM budget exceeded")
    output.update(
        study=config["study"],
        stage=stage,
        status=config["status"],
        promotion=False,
        deployment=False,
        seconds=perf_counter() - start,
        peak_rss_bytes=peak,
        binding=binding,
    )
    raw = (
        json.dumps(output, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    store._atomic(target, lambda f: f.write(raw))
    print(stage, store.sha(target), output["seconds"], peak)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    run(parser.parse_args().stage)
