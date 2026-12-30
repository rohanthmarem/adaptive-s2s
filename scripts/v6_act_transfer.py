from __future__ import annotations

import argparse
import json
import os
import sys
from time import perf_counter

if __name__ == "__main__":
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[variable] = "1"

import numpy as np

from scripts import v6_act_transfer_panel as surface
from scripts import v6_conditioned_act as reader
from scripts import v6_conditioned_act_data as language
from scripts import v6_conditioned_act_grade as locked
from scripts import v6_conditioned_act_run as prior
from scripts import v6_reasoning_acts_store as store
from scripts.v6_reasoning_acts_inputs import digest

PLAN = store.PLAN.with_name("act_transfer_plan.json")
PLAN_SHA = "4ed4e45f59c61eb436301f68de3e9788ace93bd8371351e256fa57c996fc9617"
ROOT = store.PRIVATE / "act_transfer"
STAGES = ("predict", "score", "replay")
SOURCES = (
    "scripts/v6_act_transfer.py",
    "scripts/v6_act_transfer_score.py",
    "tests/test_v6_act_transfer.py",
)


def routes(conditional, full, light, opposite, batch):
    if full.shape != light.shape or not np.array_equal(
        full.any(axis=1), light.any(axis=1)
    ):
        raise ValueError("Act posterior coverage differs between routes")
    uninformative = np.full_like(full, 1 / 3, dtype=np.float64)
    uninformative[~full.any(axis=1)] = 0
    columns = {
        "marginal": [],
        "hard_route": [],
        "light_marginal": [],
        "no_audio": [],
        "opposite_query": [],
    }
    for start in range(0, len(conditional), batch):
        span = slice(start, start + batch)
        scores = conditional[span]
        columns["marginal"].append(reader.route(scores, full))
        columns["hard_route"].append(reader.route(scores, full, hard=True))
        columns["light_marginal"].append(reader.route(scores, light))
        columns["no_audio"].append(reader.route(scores, uninformative))
        columns["opposite_query"].append(
            reader.route(conditional[opposite[span]], full)
        )
    return {k: np.concatenate(v, axis=1) for k, v in columns.items()}


def predict(model, blind, config):
    if "scripts.v6_act_transfer_panel_key" in sys.modules:
        raise ValueError("Use a fresh process without the answer key")
    prompts = surface.public_prompts()
    hashes = surface.prompt_hashes()
    if not np.array_equal(language.identities(prompts), hashes):
        raise ValueError("Wrong language order")
    batch = config["batch"]
    conditional = np.concatenate(
        [
            reader.predict(model, prompts[start : start + batch])["product"]
            for start in range(0, len(prompts), batch)
        ]
    )
    result = routes(
        conditional,
        blind["full"],
        blind["light"],
        language.counterparts(prompts),
        batch,
    )
    if list(result) != config["arms"] or any(
        list(v.shape) != config["all_pairs"] for v in result.values()
    ):
        raise ValueError("Incomplete anonymous transfer predictions")
    return {"conditional": conditional, "text_id": hashes, "id": blind["id"], **result}


def path(stage):
    return PLAN.with_name("act_transfer_" + stage + ".json")


def inputs(stage):
    if store.committed(PLAN) != PLAN_SHA:
        raise ValueError("Transfer preregistration drift")
    config = json.loads(PLAN.read_bytes())
    if {
        name: store.committed(store.PROJECT / name) for name in config["pins"]
    } != config["pins"]:
        raise ValueError("Changed transfer panel or base receipt")
    plan, binding, previous = locked.inputs("replay")
    source = {name: store.committed(store.PROJECT / name) for name in SOURCES}
    identity = {"plan": PLAN_SHA, "source": source, "upstream": binding, "receipts": {}}
    records = {}
    for earlier in STAGES[: STAGES.index(stage)]:
        stamp = store.committed(path(earlier))
        report = json.loads(path(earlier).read_bytes())
        if (
            report["binding"] != identity
            or report["stage"] != earlier
            or report["study"] != "P62"
            or store.sha(path(earlier)) != stamp
        ):
            raise ValueError("Changed transfer receipt")
        identity["receipts"][earlier] = stamp
        records[earlier] = report
    return config, identity, records, plan, previous


def evaluate(stage, config, binding, records, plan, previous):
    blind, proof, verified = prior.frozen(store.local(prior.legacy.ROOT), plan["pins"])
    archive = store.local(ROOT / "predictions.npz")
    if verified != previous["predict"]["P54C"]:
        raise ValueError("Changed speech posterior")
    if stage in ("predict", "replay"):
        predicted = predict(prior.load("fit", previous), blind, config["predict"])
    if stage == "predict":
        if not archive.exists():
            store.save(archive, predicted, binding, {})
        saved, meta = store.load(archive, binding)
        if digest(saved) != digest(predicted):
            raise ValueError("Conflicting transfer archive")
        return {
            **meta,
            "blind": True,
            "choices": digest(saved),
            "shape": list(saved["marginal"].shape),
        }
    record = records["predict"]
    saved, _ = store.load(archive, record["binding"], record["sha"])
    if (
        record["blind"] is not True
        or digest(saved) != record["choices"]
        or (stage == "replay" and digest(predicted) != record["choices"])
    ):
        raise ValueError("Transfer choices failed replay")
    from scripts import v6_act_transfer_score as grade

    _, data, _, _ = prior.references(store.local(prior.legacy.ROOT), plan, proof, blind)
    sizes = json.loads(PLAN.with_name("act_transfer_panel_plan.json").read_bytes())[
        "reuse"
    ]
    results = grade.score(
        saved,
        data,
        prior.load("predict", previous),
        previous["score"]["results"]["panels"],
        config,
        sizes,
    )
    if stage == "score":
        return {"results": results}
    if results != records["score"]["results"]:
        raise ValueError("Sealed action metrics did not replay")
    return {
        "reproduced": True,
        "choices": record["choices"],
        "score": binding["receipts"]["score"],
    }


def run(stage):
    started = perf_counter()
    if any(os.environ.get(key) != "1" for key in prior.THREADS):
        raise ValueError("Use one CPU thread")
    target = store.local(ROOT / path(stage).name)
    if any(p.exists() or p.is_symlink() for p in (path(stage), target)):
        raise FileExistsError("Already sealed")
    bundle = inputs(stage)
    report = evaluate(stage, *bundle)
    if inputs(stage) != bundle:
        raise ValueError("Transfer dependencies changed during run")
    config, binding = bundle[:2]
    peak = store.peak_bytes()
    if peak >= config["memory_mib"] * 1024**2:
        raise MemoryError("Transfer exceeded budget")
    report.update(
        study="P62",
        stage=stage,
        binding=binding,
        status=config["status"],
        seconds=perf_counter() - started,
        peak_rss_bytes=peak,
        promotion=False,
        deployment=False,
    )
    raw = (
        json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    store._atomic(target, lambda f: f.write(raw))
    print(stage, store.sha(target), round(report["seconds"], 3), peak)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    run(parser.parse_args().stage)
