from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile
from importlib import metadata
from tempfile import NamedTemporaryFile
from time import perf_counter


if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np

from scripts import v6_reasoning_acts_store as store
from scripts import v6_semantic_act_data as data
from scripts import v6_semantic_act_encoder as nli
from scripts import v6_semantic_act_fit as trainer
from scripts.v6_reasoning_acts_inputs import digest


ARCHIVE = nli.ROOT / "fit.npz"
RECEIPT = nli.PLAN.with_name("semantic_act_fit.json")
ROWS = 5328
MAX_ARCHIVE = 24 * 1024 ** 2


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _identity(report):
    return hashlib.sha256(_json(report)).hexdigest()


def _runtime_version():
    for name in ("onnxruntime", "onnxruntime-silicon", "onnxruntime-gpu"):
        try:
            return name + " " + metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    raise RuntimeError("Install ONNX Runtime before fitting")


def registration():
    plan = nli.protocol()
    if store.committed(nli.PLAN) != nli.PROTOCOL or plan["promotion"] or plan["deployment"]:
        raise ValueError("Unregistered P70 run")
    for source, expected in plan["pins"].items():
        if store.committed(nli.PROJECT / source) != expected:
            raise ValueError("Changed training dependency")
    return {
        "study": "P70", "plan": nli.PROTOCOL,
        "source": {name: store.committed(nli.PROJECT / name) for name in plan["source"]},
        "assets": nli.verify_assets(), "numpy": np.__version__, "python": sys.version,
        "tokenizers": metadata.version("tokenizers"), "runtime": _runtime_version(),
    }


def _empty(path):
    if path.is_symlink() or path.resolve() != path or path.exists():
        raise FileExistsError("Expected unused local P70 destination")


def _publish(value):
    _empty(RECEIPT)
    with NamedTemporaryFile(dir=RECEIPT.parent, prefix=".semantic.") as temp:
        temp.write(json.dumps(value, allow_nan=False, indent=2, sort_keys=True).encode() + b"\n")
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, RECEIPT)


def _pack(state, oof):
    return {**state, **{"oof." + name: arr for name, arr in oof.items()}}


def _check_cost(cost):
    if (
        type(cost["peak_rss_bytes"]) is not int or not 0 < cost["peak_rss_bytes"] <= nli.LIMIT
        or type(cost["seconds"]) is not float or not 0 < cost["seconds"] < float("inf")
    ):
        raise ValueError("Invalid P70 fit resources")
    for mode in ("cold_ns", "warm_ns"):
        if len(cost[mode]) != 12 or any(type(v) is not int or v <= 0 for v in cost[mode]):
            raise ValueError("Missing P70 latency measurement")
    stats = cost["encoder"]
    if (
        set(stats) != {"hits", "batches", "pairs", "padded_tokens", "load_ns", "compute_ns"}
        or any(type(v) is not int or v <= 0 for v in stats.values())
        or stats["pairs"] != 3 * stats["batches"]
    ):
        raise ValueError("Invalid NLI workload")


def _read(binding, expected=None):
    path = store.local(ARCHIVE)
    if path.stat().st_size > MAX_ARCHIVE:
        raise ValueError("Oversized private fit")
    with zipfile.ZipFile(path) as archive:
        if sum(entry.file_size for entry in archive.infolist()) > MAX_ARCHIVE:
            raise ValueError("Oversized private arrays")
    arrays, record = store.load(path, binding, expected)
    if set(record) != {"sha", "audit", "cost"} or record["sha"] != store.sha(path):
        raise ValueError("Invalid P70 fit record")
    _check_cost(record["cost"])
    state = {k: v for k, v in arrays.items() if not k.startswith("oof.")}
    forecasts = {k[4:]: v for k, v in arrays.items() if k.startswith("oof.")}
    trainer.validate(state, forecasts, ROWS)
    return state, forecasts, record


def _compute():
    start = perf_counter()
    panel = data.training()
    engine = nli.Encoder()
    state, forecasts = trainer.fit(panel, engine)
    report = trainer.audit(panel, state, forecasts)
    cost = trainer.costs(panel, state, engine) | {
        "encoder": engine.stats(), "seconds": perf_counter() - start, "peak_rss_bytes": nli.rss(),
    }
    _check_cost(cost)
    return _pack(state, forecasts), report, cost


def fit():
    _empty(ARCHIVE)
    _empty(RECEIPT)
    binding = registration()
    arrays, report, cost = _compute()
    if binding != registration():
        raise ValueError("P70 dependencies changed during fit")
    store.save(ARCHIVE, arrays, binding, {"audit": _identity(report), "cost": cost})
    state, forecasts, record = _read(binding)
    if digest(_pack(state, forecasts)) != digest(arrays) or record["audit"] != _identity(report) or record["cost"] != cost:
        raise ValueError("Changed saved fit")
    return record


def seal():
    _empty(RECEIPT)
    binding = registration()
    state, forecasts, record = _read(binding)
    report = trainer.audit(data.training(), state, forecasts)
    if record["audit"] != _identity(report) or binding != registration() or store.sha(ARCHIVE) != record["sha"]:
        raise ValueError("P70 fit changed before seal")
    result = {
        "study": "P70", "stage": "fit", "promotion": False, "deployment": False,
        "binding": binding, "record": record, "training_only": report,
    }
    nli.rss()
    _publish(result)
    return result


def _frozen():
    seal_sha = store.committed(RECEIPT)
    binding = registration()
    receipt = json.loads(RECEIPT.read_bytes())
    if (
        receipt["study"] != "P70" or receipt["stage"] != "fit"
        or receipt["deployment"] is not False or receipt["promotion"] is not False
        or receipt["binding"] != binding or store.sha(RECEIPT) != seal_sha
    ):
        raise ValueError("Changed P70 source or seal")
    state, forecasts, record = _read(binding, receipt["record"]["sha"])
    report = receipt["training_only"]
    if (
        _json(record) != _json(receipt["record"]) or record["audit"] != _identity(report)
        or digest(state) != report["state"] or digest(forecasts) != report["oof"]
    ):
        raise ValueError("Inconsistent P70 seal")
    return state, forecasts, receipt


def load():
    return _frozen()[0]


def verify():
    state, forecasts, receipt = _frozen()
    arrays, report, cost = _compute()
    if (
        digest(_pack(state, forecasts)) != digest(arrays)
        or _json(report) != _json(receipt["training_only"])
        or _frozen()[2] != receipt
    ):
        raise ValueError("P70 training replay changed")
    return {"state": report["state"], "oof": report["oof"], "replay_cost": cost}


def main():
    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--fit", action="store_true")
    options.add_argument("--seal", action="store_true")
    options.add_argument("--verify", nargs="?", const="fit", choices=("fit",))
    args = parser.parse_args()
    start = perf_counter()
    if args.fit:
        stage, result = "fit", fit()
    elif args.seal:
        result = seal()
        stage, result = "seal", {"sha": store.sha(RECEIPT), "arms": result["training_only"]["arms"]}
    else:
        stage, result = "verify", verify()
    print(json.dumps({
        "stage": stage, "result": result, "seconds": perf_counter() - start, "peak_rss_bytes": nli.rss(),
    }, allow_nan=False))


if __name__ == "__main__":
    main()
