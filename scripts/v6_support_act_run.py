from __future__ import annotations

import argparse
import json
import os
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter


THREADS = ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "OPENBLAS_NUM_THREADS")
if __name__ == "__main__":
    for key in THREADS:
        os.environ[key] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np

from scripts import v6_conditioned_act_data as language
from scripts import v6_reasoning_acts_store as store
from scripts import v6_semantic_act_encoder as nli
from scripts import v6_support_act as model
from scripts import v6_support_act_fit as training
from scripts.v6_reasoning_acts_inputs import digest, validate_probs


PLAN = nli.PLAN.with_name("support_act_plan.json")
MANIFEST = PLAN.with_name("support_act_sources.json")
PROTOCOL = "99f52432966403606aee3a90c6cb9434fd54254d77f3e697a6098312460a4166"
ROOT = store.PRIVATE / "support_act"
STAGES = ("fit", "predict", "score", "replay")
PANELS = ("original", "transfer", "natural")
ROUTES = ("marginal", "hard_route", "light_marginal", "no_audio", "opposite_query")


def path(stage):
    if stage not in STAGES:
        raise ValueError("Unknown P78 stage")
    return PLAN.with_name(f"support_act_{stage}.json")


def preflight():
    if store.committed(PLAN) != PROTOCOL:
        raise ValueError("P78 preregistration changed")
    spec = json.loads(PLAN.read_bytes())
    stamp = store.committed(MANIFEST)
    expected = {src: store.committed(store.PROJECT / src) for src in spec["sources"]}
    if (
        json.loads(MANIFEST.read_bytes()) != {"study": "P78", "plan": PROTOCOL, "sources": expected}
        or {src: store.committed(store.PROJECT / src) for src in spec["pins"]} != spec["pins"]
        or list(STAGES) != spec["operating"]["stages"] or list(model.ARMS) != spec["arms"]
        or list(ROUTES) != spec["evaluation"]["routes"] or set(PANELS) != set(spec["evaluation"]["panels"])
        or spec["pins"]["experiments/encoder_v6/semantic_act_plan.json"] != nli.PROTOCOL
        or spec["promotion"] or spec["deployment"]
    ):
        raise ValueError("Changed P78 source, reference or route")
    return spec, {"plan": PROTOCOL, "manifest": stamp, "python": sys.version, "numpy": np.__version__, "receipts": {}}


def registration(stage):
    spec, binding = preflight()
    records = {}
    for earlier in STAGES[:STAGES.index(stage)]:
        source = path(earlier)
        code = store.committed(source)
        value = json.loads(source.read_bytes())
        if (
            value["study"] != spec["study"] or value["stage"] != earlier or value["binding"] != binding
            or value["promotion"] is not False or value["deployment"] is not False
            or not 0 < value["peak_rss_bytes"] <= nli.LIMIT or not 0 < value["seconds"] < float("inf")
            or store.sha(source) != code
        ):
            raise ValueError("Broken P78 stage chain")
        records[earlier] = value
        binding["receipts"][earlier] = code
    return spec, binding, records


def _bank(name):
    if name not in (*PANELS, "fit"):
        raise ValueError("Unknown archive")
    return store.local(ROOT / (name + ".npz"))


def _archive(name, arrays, binding, previous):
    target = _bank(name)
    context = binding | {"bank": name}
    if previous is None and not target.exists():
        store.save(target, arrays, context, {})
    other, proof = store.load(target, context, None if previous is None else previous["sha"])
    proof["digest"] = digest(arrays)
    if proof["digest"] != digest(other) or previous is not None and proof != previous:
        raise ValueError("Private numeric replay differs")
    return proof


def sealed(name, record):
    expected = record["archives"][name]
    state, proof = store.load(_bank(name), record["binding"] | {"bank": name}, expected["sha"])
    if expected != proof | {"digest": digest(state)}:
        raise ValueError("Unregistered P78 arrays")
    return state


def _state(record):
    state = {k: v for k, v in sealed("fit", record).items() if not k.startswith("oof.")}
    model.validate(state)
    return state


def load():
    return _state(registration("predict")[2]["fit"])


def encoder():
    from scripts import v6_semantic_act_run as trained

    if trained.registration() != json.loads(trained.RECEIPT.read_bytes())["binding"]:
        raise ValueError("P70 assets or fitted runtime drifted")
    return nli.Encoder()


def fit(binding, engine, prior=None):
    data = training.p70.training()
    arrays, report = training.fit(data, engine)
    proof = _archive("fit", arrays, binding, None if prior is None else prior["archives"]["fit"])
    if prior is not None:
        if report != prior["audit"]:
            raise ValueError("Different training diagnostics")
        return
    latency = training.profile(data, arrays, engine)
    return {"audit": report, "archives": {"fit": proof}, "latency": latency, "encoder": engine.stats()}


def _blind():
    from scripts import v6_semantic_transfer as reference

    if any(key in sys.modules for key in reference.KEYS):
        raise ValueError("Forecast before importing evaluation keys")
    return reference


def forecast(rows, hashes, blind, state, engine, batch):
    reference = _blind()
    recordings, full, light = blind["id"], blind["full"], blind["light"]
    if (
        not np.array_equal(language.identities(rows), hashes) or hashes.dtype != np.uint8
        or len(set(map(bytes, hashes))) != len(rows) or recordings.dtype != np.uint8
        or recordings.shape != (len(full), 32) or len(set(map(bytes, recordings))) != len(full)
    ):
        raise ValueError("Changed text identity or recording order")
    valid = full.any(axis=1)
    for x in (full, light):
        validate_probs(x, valid)
    opposite = language.counterparts(rows)
    semantic, lexical = model.Features(engine), model.Features(model.p70.lexical)
    mode = np.empty((len(rows), 3))
    facts = np.empty((len(rows), 2))
    available = np.empty(len(rows), bool)
    conditional = {name: np.empty((len(rows), 3, 4)) for name in model.ARMS}
    start = perf_counter()
    for i, messages in enumerate(rows):
        reading, tables = model.predict_all(state, messages, semantic, lexical)
        mode[i], facts[i], available[i] = reading.mode, reading.facts, reading.available
        if set(tables) != set(model.ARMS):
            raise ValueError("Absent semantic ablation")
        for name, table in tables.items():
            if table.shape != (3, 4) or table.dtype != np.float64:
                raise ValueError("Invalid conditional table")
            conditional[name][i] = table
        if i % 128 == 0:
            nli.rss()
    reader = perf_counter()
    result = {"id": recordings, "text_id": hashes, "mode": mode, "facts": facts, "available": available}
    for name, scores in conditional.items():
        choices = reference.transfer.routes(scores, full, light, opposite, batch)
        if set(choices) != set(ROUTES):
            raise ValueError("Missing P74 control")
        result[name + ".conditional"] = scores
        result.update({name + "." + key: value for key, value in choices.items()})
        nli.rss()
    _blind()
    return result, {
        "crossed": [len(full), len(rows)], "unmatched": int((~available).sum()),
        "reader_seconds": reader - start, "route_seconds": perf_counter() - reader,
    }


def predict(spec, binding, blind, state, engine, prior=None):
    config = spec["evaluation"]
    inputs = _blind().panels()
    if {name: len(rows) for name, (rows, _) in inputs.items()} != config["panels"]:
        raise ValueError("Incomplete P74 text panels")
    stats, archives = {}, {}
    for name in PANELS:
        engine.clear()
        before = engine.stats()
        values, report = forecast(*inputs[name], blind, state, engine, config["batch"])
        archives[name] = _archive(name, values, binding, None if prior is None else prior["archives"][name])
        report["encoder"] = {k: v - before[k] for k, v in engine.stats().items() if k != "load_ns"}
        stats[name] = report
        del values
    return {"blind": True, "archives": archives, "panels": stats, "load_ns": engine.stats()["load_ns"]}


def join_banks(config, reference, earlier, seal, blind):
    if (
        seal.get("blind") is not True or earlier.get("blind") is not True
        or set(seal["archives"]) != set(config["panels"]) or set(earlier["panels"]) != set(config["panels"])
    ):
        raise ValueError("Missing blind forecast")
    current, previous = {}, {}
    for name, width in config["panels"].items():
        old = earlier["panels"][name]
        prior, _ = store.load(reference.bank(name), earlier["binding"] | {"panel": name}, old["sha"])
        item = sealed(name, seal)
        if (
            digest(prior) != old["choices"] or len(item["text_id"]) != width
            or not np.array_equal(item["id"], blind["id"])
            or any(not np.array_equal(item[k], prior[k]) for k in ("id", "text_id"))
            or seal["panels"][name]["crossed"] != old["crossed"]
        ):
            raise ValueError("P74B recording, panel, or choice drift")
        current[name] = item
        previous[name] = {arm: reference.reader_view(prior, arm) for arm in ("semantic", "p60")}
        del prior
        nli.rss()
    return current, previous


def execute(stage, spec, binding, records):
    if stage == "fit":
        return fit(binding, encoder())
    reference = _blind()
    config, ancestry, earlier, _, base, chain = reference.registration("replay")
    replay = json.loads(reference.path("replay").read_bytes())
    protocol = spec["evaluation"]
    if (
        replay["binding"] != ancestry or replay["reproduced"] is not True
        or replay["score"] != ancestry["receipts"]["score"]
        or replay["choices"] != {k: v["choices"] for k, v in earlier["predict"]["panels"].items()}
        or any(config[k] != protocol[k] for k in ("panels", "counts", "batch", "missing", "tie", "postseal"))
        or config["controls"] != protocol["routes"]
    ):
        raise ValueError("Incompatible P74B replay")
    prior = reference.transfer.prior
    root = store.local(prior.legacy.ROOT)
    blind, proof, evidence = prior.frozen(root, base["pins"])
    if evidence != chain["predict"]["P54C"] or len(blind["id"]) != protocol["counts"][0]:
        raise ValueError("Unregistered recording posterior")
    state = _state(records["fit"])
    if stage == "predict":
        return predict(spec, binding, blind, state, encoder())
    seal = records["predict"]
    if stage == "replay":
        engine = encoder()
        fit(records["fit"]["binding"], engine, records["fit"])
        predict(spec, seal["binding"], blind, state, engine, seal)
        del engine
    current, previous = join_banks(protocol, reference, earlier["predict"], seal, blind)
    from scripts import v6_support_act_score as grade

    _, data, _, _ = prior.references(root, base, proof, blind)
    if [3 * int(data.selections[k].sum()) for k in protocol["masks"]] != protocol["counts"]:
        raise ValueError("Selection masks changed")
    results = grade.score(config, current, previous, earlier["score"]["results"], state, data, blind)
    if stage == "score":
        return {"results": results}
    if results != records["score"]["results"]:
        raise ValueError("Score changed on replay")
    return {
        "reproduced": True, "fit": records["fit"]["archives"], "forecasts": seal["archives"],
        "score": binding["receipts"]["score"],
    }


def run(stage):
    if any(os.environ.get(name) != "1" for name in THREADS) or os.environ.get("TOKENIZERS_PARALLELISM") != "false":
        raise ValueError("Use CPU1 and serial tokenization")
    if stage == "preflight":
        print("P78", preflight()[1]["manifest"], flush=True)
        return
    target = path(stage)
    if target.exists() or target.is_symlink() or target.resolve() != target:
        raise FileExistsError("Expected an unused aggregate destination")
    start = perf_counter()
    setup = registration(stage)
    output = execute(stage, *setup)
    if setup != registration(stage):
        raise ValueError("Stage inputs or source changed")
    output.update(
        study="P78", stage=stage, status=setup[0]["status"], promotion=False, deployment=False, binding=setup[1],
        seconds=perf_counter() - start, peak_rss_bytes=nli.rss(),
    )
    payload = (json.dumps(output, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    nli.rss()
    with NamedTemporaryFile(dir=target.parent, prefix=".support.") as temp:
        temp.write(payload)
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, target)
    print(stage, store.sha(target), output["seconds"], output["peak_rss_bytes"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("preflight", *STAGES))
    run(parser.parse_args().stage)
