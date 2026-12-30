from __future__ import annotations

import argparse
import json
import os
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

THREADS = (
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)
if __name__ == "__main__":
    for key in THREADS:
        os.environ[key] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np

from scripts import v6_intent_retrieval as model
from scripts import v6_reasoning_acts_store as store
from scripts import v6_support_act_run as parent
from scripts import v6_turn_text as mini
from scripts.v6_reasoning_acts_inputs import digest, validate_probs

PLAN = parent.PLAN.with_name("intent_retrieval_plan.json")
MANIFEST = PLAN.with_name("intent_retrieval_sources.json")
ROOT = store.PRIVATE / "intent_retrieval"
PROTOCOL = "fac28b05270981d0b9c40f491ed32d9ae3e3bafe723231c586e94f8172b4aa7e"


def path(stage):
    if stage not in parent.STAGES:
        raise ValueError("Unknown P81 stage")
    return PLAN.with_name(f"intent_retrieval_{stage}.json")


def preflight():
    if store.committed(PLAN) != PROTOCOL:
        raise ValueError("Changed P81 protocol")
    spec = json.loads(PLAN.read_bytes())
    fit = spec["fit"]
    parent.preflight()
    stamp = store.committed(MANIFEST)
    sources = {k: store.committed(store.PROJECT / k) for k in spec["sources"]}
    if (
        json.loads(MANIFEST.read_bytes())
        != {"study": "P81", "plan": PROTOCOL, "sources": sources}
        or {k: store.committed(store.PROJECT / k) for k in spec["pins"]} != spec["pins"]
        or spec["arms"] != list(model.prior.ARMS)
        or spec["operating"]["stages"] != list(parent.STAGES)
        or spec["deployment"]
        or spec["promotion"]
        or fit["temperature"] != model.TEMPERATURE
        or (fit["mini_weights"], fit["background_weights"], fit["bias"])
        != tuple(map(list, (model.MINI, model.BACKGROUND, model.BIAS)))
    ):
        raise ValueError("Changed retrieval code, input or model")
    return spec, {
        "plan": PROTOCOL,
        "manifest": stamp,
        "python": sys.version,
        "numpy": np.__version__,
        "receipts": {},
    }


def inputs():
    if any(
        store.sha(mini.BASE / k) != signature
        for k, signature in mini.SPEC["files"].items()
    ):
        raise ValueError("Changed MiniLM sentence encoder")
    return preflight()


def registration(stage):
    spec, binding = inputs()
    records = {}
    for name in parent.STAGES[: parent.STAGES.index(stage)]:
        source = path(name)
        signature = store.committed(source)
        value = json.loads(source.read_bytes())
        if (
            value["binding"] != binding
            or value["study"] != "P81"
            or value["stage"] != name
            or value["promotion"] is not False
            or value["deployment"] is not False
            or not 0 < value["peak_rss_bytes"] <= parent.nli.LIMIT
            or not 0 < value["seconds"] < float("inf")
            or store.sha(source) != signature
        ):
            raise ValueError("Broken P81 lineage")
        records[name] = value
        binding["receipts"][name] = signature
    return spec, binding, records


def location(name):
    if name not in (*parent.PANELS, "fit"):
        raise ValueError("Unknown archive")
    return store.local(ROOT / f"{name}.npz")


def archive(name, arrays, binding, previous=None):
    target = location(name)
    context = binding | {"bank": name}
    if previous is None and not target.exists():
        store.save(target, arrays, context, {})
    saved, proof = store.load(
        target, context, None if previous is None else previous["sha"]
    )
    proof["digest"] = digest(saved)
    if digest(arrays) != proof["digest"] or previous is not None and previous != proof:
        raise ValueError("Unreproducible private P81 arrays")
    return proof


def sealed(name, record):
    expected = record["archives"][name]
    arrays, proof = store.load(
        location(name), record["binding"] | {"bank": name}, expected["sha"]
    )
    if proof | {"digest": digest(arrays)} != expected:
        raise ValueError("Forecast or training data changed")
    return arrays


def fit(binding, original, previous=None):
    parent._blind()
    engine = parent.encoder()
    arrays, report = model.fit(model.Keys(engine, mini.encoder()), original["audit"])
    prior = None if previous is None else previous["archives"]["fit"]
    proof = archive("fit", arrays, binding, prior)
    if previous is not None and report != previous["audit"]:
        raise ValueError("Selection changed on replay")
    return {"archives": {"fit": proof}, "audit": report, "engine": engine.stats()}


def reader(state, record):
    bank = sealed("fit", record)
    index = int(bank["index"].item())
    if index != record["audit"]["selected"]:
        raise ValueError("Unregistered operating point")
    return model.Reader(
        state, bank, index, model.Keys(parent.encoder(), mini.encoder())
    )


def load():
    return reader(parent.load(), registration("predict")[2]["fit"])


def forecast(rows, hashes, blind, reader, batch):
    ref = parent._blind()
    full, light, ids = blind["full"], blind["light"], blind["id"]
    if (
        not np.array_equal(parent.language.identities(rows), hashes)
        or hashes.dtype != np.uint8
        or len(set(map(bytes, hashes))) != len(rows)
        or ids.shape != (len(full), 32)
        or ids.dtype != np.uint8
        or len(set(map(bytes, ids))) != len(ids)
    ):
        raise ValueError("Text or recording identity changed")
    for x in full, light:
        validate_probs(x, full.any(axis=1))
    opposite = parent.language.counterparts(rows)
    readings, tables = zip(*(reader.all(row) for row in rows), strict=True)
    result = {
        "id": ids,
        "text_id": hashes,
        "mode": np.stack([r.mode for r in readings]),
        "facts": np.stack([r.facts for r in readings]),
        "available": np.array([r.available for r in readings]),
    }
    for name in model.prior.ARMS:
        scores = np.stack([t[name] for t in tables])
        decisions = ref.transfer.routes(scores, full, light, opposite, batch)
        if set(decisions) != set(parent.ROUTES):
            raise ValueError("Missing acoustic control")
        result[name + ".conditional"] = scores
        result.update({name + "." + k: v for k, v in decisions.items()})
        parent.nli.rss()
    parent._blind()
    return result


def predict(protocol, binding, blind, instance, previous=None):
    inputs = parent._blind().panels()
    if {name: len(x[0]) for name, x in inputs.items()} != protocol["panels"]:
        raise ValueError("Unexpected P74B panel inventory")
    archives = {}
    for name in parent.PANELS:
        values = forecast(*inputs[name], blind, instance, protocol["batch"])
        prior = previous["archives"][name] if previous is not None else None
        archives[name] = archive(name, values, binding, prior)
        del values
    return {"blind": True, "archives": archives}


def match(now, before):
    if any(
        not np.array_equal(now[k], before[k])
        for k in ("id", "text_id", "facts", "available", "lexical.conditional")
    ):
        raise ValueError("Changed recording, row, support or lexical branch")


def execute(stage, spec, binding, records):
    original = parent.registration("predict")[2]["fit"]
    if stage == "fit":
        return fit(binding, original)
    ref = parent._blind()
    config, _, earlier, _, base, chain = ref.registration("replay")
    protocol = spec["evaluation"]
    prior = ref.transfer.prior
    root = store.local(prior.legacy.ROOT)
    blind, proof, evidence = prior.frozen(root, base["pins"])
    if (
        evidence != chain["predict"]["P54C"]
        or len(blind["id"]) != protocol["counts"][0]
        or any(
            config[k] != protocol[k]
            for k in ("panels", "counts", "batch", "missing", "tie", "postseal")
        )
        or config["controls"] != protocol["routes"]
    ):
        raise ValueError("P54C, P74B or control drift")
    state = parent._state(original)
    if stage == "predict":
        return predict(protocol, binding, blind, reader(state, records["fit"]))
    seal = records["predict"]
    if seal["blind"] is not True:
        raise ValueError("Unsealed forecasts")
    if stage == "replay":
        fit(records["fit"]["binding"], original, records["fit"])
        predict(protocol, seal["binding"], blind, reader(state, records["fit"]), seal)
    current = {k: sealed(k, seal) for k in parent.PANELS}
    old = parent.registration("score")[2]["predict"]
    control, reference = parent.join_banks(
        protocol, ref, earlier["predict"], old, blind
    )
    for key, item in current.items():
        match(item, control[key])
    del control
    from scripts import v6_support_act_score as grade

    _, data, _, _ = prior.references(root, base, proof, blind)
    if [3 * int(data.selections[k].sum()) for k in protocol["masks"]] != protocol[
        "counts"
    ]:
        raise ValueError("Invalid acoustic coverage")
    results = grade.score(
        config, current, reference, earlier["score"]["results"], state, data, blind
    )
    natural = results["panels"]["natural"]["selections"]["full"]
    for metric in ("joint", "strict8"):
        results["checks"]["beats_shuffled_" + metric] = (
            natural["paired"][metric]["shuffled"]["interval"][0] > 0
        )
    if stage == "score":
        return {"results": results}
    if results != records["score"]["results"]:
        raise ValueError("Replayed metrics changed")
    return {
        "reproduced": True,
        "fit": records["fit"]["archives"],
        "forecasts": seal["archives"],
        "score": binding["receipts"]["score"],
    }


def run(stage):
    if stage == "preflight":
        print("P81", inputs()[1]["manifest"], flush=True)
        return
    target = path(stage)
    if target.exists() or target.resolve() != target or target.is_symlink():
        raise FileExistsError("Use an unused stage destination")
    start = perf_counter()
    setup = registration(stage)
    output = execute(stage, *setup)
    if setup != registration(stage):
        raise ValueError("P81 inputs or code changed")
    output.update(
        study="P81",
        stage=stage,
        status=setup[0]["status"],
        promotion=False,
        deployment=False,
        binding=setup[1],
        seconds=perf_counter() - start,
        peak_rss_bytes=parent.nli.rss(),
    )
    payload = (
        json.dumps(output, sort_keys=True, allow_nan=False, indent=2) + "\n"
    ).encode()
    parent.nli.rss()
    with NamedTemporaryFile(dir=target.parent, prefix=".intent.") as tmp:
        tmp.write(payload)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, target)
    print(
        stage,
        store.sha(target),
        output["seconds"],
        output["peak_rss_bytes"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("preflight", *parent.STAGES))
    run(parser.parse_args().stage)
