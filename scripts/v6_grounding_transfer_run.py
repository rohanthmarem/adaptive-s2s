from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

THREADS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
)
if __name__ == "__main__":
    for variable in THREADS:
        os.environ[variable] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.umask(0o077)

import numpy as np

from scripts import v6_copy_reply_store as store
from scripts import v6_grounding_transfer as panel
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed


PROTOCOL = "6d3c33fe27b663135347ed6f039175d8706ec2465d75dfd3ae612997125ae0ae"
BANK = "d487e73dffe8cad386b171e7123243a6ae7ee076f11cd30ec5bff21a2f130ea5"
PLAN = Path("experiments/encoder_v6/grounding_transfer_plan.json")
AUTHORSHIP = PLAN.with_name("grounding_transfer_authorship.json")
FIXTURES = PLAN.with_name("grounding_transfer_fixtures.json")
SOURCE = PLAN.with_name("grounding_transfer_sources.json")
INPUT = PLAN.with_name("grounding_transfer_inputs.json")
PRED = PLAN.with_name("grounding_transfer_predictions.json")
VERIFY = PLAN.with_name("grounding_transfer_verified.json")
SCORE = PLAN.with_name("grounding_transfer_score.json")
WORK = Path("out/encoder_v6/grounding_transfer")
PROSE = WORK / "prose.json"
PUBLIC = WORK / "public.jsonl"
KEY = WORK / "key.jsonl"
CAPTURE = WORK / "predictions.npz"


def preflight():
    if any(os.environ.get(k) != "1" for k in THREADS) or os.environ.get("TOKENIZERS_PARALLELISM") != "false":
        raise ValueError("P82 requires single-threaded CPU execution")
    if sha(store.local(PLAN)) != PROTOCOL or sha(store.local(FIXTURES)) != BANK:
        raise ValueError("Changed P82 panel registration")
    plan = committed(PLAN)
    source = committed(store.local(SOURCE))
    fixtures = committed(FIXTURES)
    if (
        plan["study"] != "P82" or plan["deployment"] or plan["promotion"]
        or plan["panel"]["histories"] != panel.COUNT
        or tuple(plan["panel"][k] for k in ("topics", "wordings", "orders")) != panel.SHAPE[:3]
        or tuple(plan["generation"]["arms"]) != panel.ARMS or tuple(plan["panel"]["signs"]) != panel.SIGNS
        or plan["judge"]["lexicon"]["tasks"] != panel.TOPICS * 2 or plan["judge"]["lexicon"]["forms"] != 192
        or source["study"] != "P82" or source["plan"] != PROTOCOL or source["fixtures"] != BANK
        or source["authorship"] != fixtures["authorship"]
        or fixtures["protocol"] != PROTOCOL or fixtures["authorship"] != sha(store.local(AUTHORSHIP))
        or fixtures["path"] != str(PROSE) or fixtures["key_materialized"] or fixtures["resolved_identifiers"]
        or set(source["sources"]) != set(plan["sources"]) or set(source["sources"]) & set(plan["pins"])
        or store.MAX_RSS != 480 * 1024**2
    ):
        raise ValueError("P82 contract mismatch")
    for name, expected in (plan["pins"] | source["sources"]).items():
        if sha(store.local(Path(name))) != expected:
            raise ValueError(f"Changed registered source {name}")
    store.rss()
    return {
        "study": "P82", "protocol": PROTOCOL, "fixtures": BANK, "sources": sha(SOURCE),
        "frozen": _lineage(), "promotion": False, "deployment": False,
    }


def _cost(start):
    return {"seconds": float(time.perf_counter() - start), "numpy": np.__version__, "peak_rss_bytes": store.rss()}


def _author():
    from scripts import v6_grounding_transfer_pack as pack

    receipt = committed(store.local(FIXTURES))
    raw = store.local(PROSE).read_bytes()
    if len(raw) != receipt["bytes"] or panel.digest(raw) != receipt["sha256"]:
        raise ValueError("Wrong P82 wording source")
    if list(pack.NAMES) != committed(PLAN)["panel"]["states"]:
        raise ValueError("Changed state assignments")
    return pack.prepare(raw)


def inputs():
    start = time.perf_counter()
    store.unused(INPUT, PUBLIC, KEY, CAPTURE, PRED, VERIFY, SCORE)
    binding = preflight()
    bank = _author()
    record = {"binding": binding, **bank.binding()}
    if binding != preflight():
        raise ValueError("P82 inputs changed during assembly")
    store._create(PUBLIC, lambda f: f.write(bank.public()))
    store._create(KEY, lambda f: f.write(bank.private()))
    if digest(PUBLIC) != record["public"] or digest(KEY) != record["key"]:
        raise ValueError("Unsealed P82 input")
    receipt = record | _cost(start)
    store.publish(INPUT, receipt)
    return receipt


def public_inputs():
    binding = preflight()
    source = committed(store.local(INPUT))
    store.check_cost(source)
    info = source["inventory"]
    raw = store.local(PUBLIC).read_bytes()
    if (
        source["binding"] != binding or source["public"] != panel.digest(raw)
        or info["histories"] != panel.COUNT or info["forms"] != 192 or info["eligible_tasks"] != 48
        or info["full_minimal_pairs"] != 1728 or info["training_histories"] != 768
        or info["topics"] != panel.TOPICS or info["styles"] != panel.STYLES
        or info["signed"] != panel.COUNT * 2 or info["factual"] != panel.COUNT // 2
        or info["neither"] != panel.COUNT // 2 or not 2 <= info["eligible_identifiers"] <= 900
        or info["new_identifiers"] != min(48, info["eligible_identifiers"])
        or info["identifier_reuse"] is not (info["new_identifiers"] < 48)
        or any(info[key] for key in (
            "training_history_overlap", "training_identifier_overlap", "training_task_overlap", "new_forms_in_old_judge",
        ))
    ):
        raise ValueError("Changed P82 visible inputs or exclusion proof")
    return binding | {"inputs": sha(INPUT), "public": source["public"]}, panel.visible(raw)


def _lineage():
    from scripts import v6_evidence_gate_run as gate

    plan = committed(PLAN)["lineage"]
    fit = {"P73": sha(store.local(gate.run.FIT)), "P77": sha(store.local(gate.FIT))}
    if any(plan[k] != v for k, v in fit.items()):
        raise ValueError("Changed P73 or P77 fit receipt")
    return fit


def load():
    from scripts import v6_evidence_gate_run as gate

    _lineage()
    state = gate.run.load()
    gates = gate.restore(False)
    store.rss()
    return state, gates


def _audit(state, gates, priors, arrays, *, replay):
    count = sum(len(row) for row in panel.decoded(state, gates, priors, arrays, replay=replay))
    if count != len(panel.SLOTS) * panel.COUNT:
        raise ValueError("Missing signed or no-action replies")
    return count


def predict():
    start = time.perf_counter()
    store.unused(CAPTURE, PRED, VERIFY, SCORE)
    binding, priors = public_inputs()
    state, gates = load()
    before = time.perf_counter()
    arrays = panel.predict(state, gates, priors)
    seconds = time.perf_counter() - before
    count = _audit(state, gates, priors, arrays, replay=False)
    result = {
        "binding": binding, "arrays": store.fingerprint(arrays), "bytes": sum(x.nbytes for x in arrays.values()),
        "replies": count, "clocks_ns": panel.clocks(arrays), "generate_seconds": seconds, **_cost(start),
    }
    if binding != public_inputs()[0]:
        raise ValueError("Changed dependency during P82 generation")
    store.archive(CAPTURE, arrays, result)
    del arrays
    _, lock = store.read(CAPTURE, panel.FIELDS, binding)
    store.rss()
    store.publish(PRED, lock)
    return lock


def _sealed():
    binding, priors = public_inputs()
    receipt = committed(store.local(PRED))
    arrays, lock = store.read(CAPTURE, panel.FIELDS, binding, receipt)
    panel.validate(arrays, len(priors))
    if (
        lock["clocks_ns"] != panel.clocks(arrays) or lock["replies"] != panel.COUNT * len(panel.SLOTS)
        or not 0 < lock["generate_seconds"] <= lock["seconds"]
    ):
        raise ValueError("Changed P82 prediction accounting")
    proof = binding | {"predictions": sha(PRED), "arrays": lock["arrays"], "replies": lock["replies"]}
    return proof, priors, arrays


def _unchanged(proof):
    if (
        proof["predictions"] != sha(store.local(PRED)) or proof["inputs"] != sha(store.local(INPUT))
        or proof["public"] != digest(store.local(PUBLIC))
        or any(proof[k] != v for k, v in preflight().items())
        or digest(store.local(CAPTURE)) != committed(PRED)["sha"]
    ):
        raise ValueError("Changed P82 source, request or reply after sealing")


def verify():
    start = time.perf_counter()
    store.unused(VERIFY, SCORE)
    proof, priors, arrays = _sealed()
    state, gates = load()
    _audit(state, gates, priors, arrays, replay=True)
    _unchanged(proof)
    receipt = {"binding": proof, "replayed": proof["replies"], **_cost(start)}
    store.publish(VERIFY, receipt)
    return receipt


def verified():
    if not store.local(VERIFY).is_file():
        raise ValueError("Missing P82 blind replay proof")
    receipt = committed(VERIFY)
    store.check_cost(receipt)
    proof, priors, arrays = _sealed()
    if receipt["binding"] != proof or receipt["replayed"] != panel.COUNT * len(panel.SLOTS):
        raise ValueError("Unverified P82 prediction set")
    return proof | {"verified": sha(VERIFY)}, priors, arrays


def _join(*, recover=False):
    proof, priors, arrays = verified()
    bank = _author()
    record = committed(INPUT)
    if priors != bank.priors or any(record[k] != v for k, v in bank.binding().items()):
        raise ValueError("Private rederivation disagrees with P82 commitments")
    if recover and not store.local(KEY).exists():
        store._create(KEY, lambda f: f.write(bank.private()))
    if store.local(KEY).read_bytes() != bank.private() or digest(KEY) != record["key"]:
        raise ValueError("Changed answer key")
    return proof, bank, arrays


def rederive():
    start = time.perf_counter()
    proof, bank, _ = _join(recover=True)
    _unchanged(proof)
    return {"binding": proof, "reconstructed": len(bank.keys), **_cost(start)}


def grade(*, replay):
    start = time.perf_counter()
    if not replay:
        store.unused(SCORE)
    proof, bank, arrays = _join()
    from scripts import v6_grounding_transfer_grade as grading
    from scripts.v6_delivery_reply_inputs import tokenizer

    state, gates = load()
    codec = tokenizer()
    observations = panel.decoded(state, gates, bank.priors, arrays)
    result = grading.evaluate(bank, observations, arrays["permitted"], codec)
    _unchanged(proof)
    if proof["verified"] != sha(VERIFY) or digest(KEY) != committed(INPUT)["key"]:
        raise ValueError("P82 commitments changed while scoring")
    report = {"binding": proof, "result": result, "promotion": False, "deployment": False}
    if replay:
        saved = committed(store.local(SCORE))
        store.check_cost(saved)
        if saved != report | {k: saved[k] for k in ("seconds", "numpy", "peak_rss_bytes")}:
            raise ValueError("P82 aggregate did not replay")
        return saved
    receipt = report | _cost(start)
    store.publish(SCORE, receipt)
    return receipt


def main(argv=None):
    stages = {
        "preflight": preflight, "inputs": inputs, "predict": predict, "verify": verify,
        "score": lambda: grade(replay=False), "replay": lambda: grade(replay=True), "rederive": rederive,
    }
    cli = argparse.ArgumentParser()
    group = cli.add_mutually_exclusive_group(required=True)
    for stage in stages:
        group.add_argument("--" + stage, action="store_const", const=stage, dest="stage")
    mode = cli.parse_args(argv).stage
    start = time.perf_counter()
    result = stages[mode]()
    detail = result.get("inventory", result.get("result", {}).get("checks", "ok"))
    print("P82", mode, detail, _cost(start))


if __name__ == "__main__":
    main()
