from __future__ import annotations

import argparse
import os
import time

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
if __name__ == "__main__":
    for variable in THREADS:
        os.environ[variable] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np

from scripts import v6_copy_reply as model
from scripts import v6_copy_reply_capture as capture
from scripts import v6_copy_reply_store as store
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed


MODELS = tuple(f"{arm}__{k}" for arm in capture.TRAINED for k in ("tags", "weights", "grammar"))
PREDICTIONS = tuple(
    f"{name}__{k}" for name, count in capture.PANELS.items() for k in capture.layout(name, count)
)


def _cost(start):
    return {"seconds": float(time.perf_counter() - start), "peak_rss_bytes": store.rss(), "numpy": np.__version__}


def _record(binding, arrays, stats, start):
    return {
        "binding": binding, "arrays": store.fingerprint(arrays),
        "bytes": sum(a.nbytes for a in arrays.values()), "stats": stats, **_cost(start),
    }


def _pack(groups):
    return {f"{name}__{key}": v for name, group in groups.items() for key, v in group.items()}


def _unpack(arrays, name):
    return {k.split("__", 1)[1]: v for k, v in arrays.items() if k.startswith(name + "__")}


def _states(arrays):
    if set(arrays) != set(MODELS) or not np.array_equal(arrays["ce__grammar"], arrays["contrast__grammar"]):
        raise ValueError("Unmatched generator and CE control")
    return {arm: model.restore(_unpack(arrays, arm)) for arm in capture.TRAINED}


def fit_binding(source):
    return {"stage": "fit", "study": "P63", **source}


def _publish(path, lock, source):
    if store.signature() != source:
        raise ValueError("Changed P63 sources during execution")
    store.rss()
    store.publish(path, lock)
    return path, lock


def _train():
    from scripts import v6_copy_reply_fit as trainer

    raw = store.p46_packets("train_attention")
    states, stats = trainer.fit(store.means(raw["train_attention"], 1024))
    packed = _pack({arm: model.arrays(state) for arm, state in states.items()})
    _states(packed)
    return packed, {**stats, "train_margin_sha": store.fingerprint(raw)}


def fit(source, start, recover):
    store.unused(store.FIT, store.PRED, store.FORECASTS, store.SCORE)
    binding = fit_binding(source)
    if not recover:
        store.unused(store.STATE)
        arrays, stats = _train()
        store.archive(store.STATE, arrays, _record(binding, arrays, stats, start))
    restored, lock = store.read(store.STATE, MODELS, binding)
    _states(restored)
    if recover:
        arrays, stats = _train()
    if stats != lock["stats"] or store.fingerprint(arrays) != lock["arrays"]:
        raise ValueError("Inconsistent training recovery")
    return _publish(store.FIT, lock, source)


def frozen_fit(source, *, replay=False):
    arrays, lock = store.read(store.STATE, MODELS, fit_binding(source), committed(store.local(store.FIT)))
    if replay:
        fresh, stats = _train()
        if store.fingerprint(fresh) != lock["arrays"] or lock["stats"] != stats:
            raise ValueError("Non-reproducible P63 fit")
    return _states(arrays)


def _priors(codec):
    result = {}
    for name, n in capture.PANELS.items():
        table = store.prompt_packet(name, ("ids", "prior"))
        result[name] = capture.prior_turns(table["ids"], table["prior"], n, codec)
    return result


def _binding(source):
    return {"study": "P63", "stage": "forecast", "fit": sha(store.local(store.FIT)), **source}


def _read(source, states, rows, *, seal, replay):
    arrays, lock = store.read(store.FORECASTS, PREDICTIONS, _binding(source), seal)
    outputs, stats = {}, {}
    for name, priors in rows.items():
        table = _unpack(arrays, name)
        outputs[name] = capture.read_panel(states, name, table, priors, replay=replay)
        stats[name] = capture.summary(name, table, priors)
    if stats != lock["stats"]:
        raise ValueError("Changed forecast order or timing")
    return outputs, lock


def predict(source, start, recover):
    from scripts.v6_delivery_reply_inputs import tokenizer

    store.unused(store.PRED, store.SCORE)
    if not recover:
        store.unused(store.FORECASTS)
    states = frozen_fit(source)
    binding = _binding(source)
    rows = _priors(tokenizer())
    if not recover:
        tables, stats = {}, {}
        for name, priors in rows.items():
            tables[name] = capture.predict_panel(states, name, priors)
            stats[name] = capture.summary(name, tables[name], priors)
            store.rss()
        arrays = _pack(tables)
        store.archive(store.FORECASTS, arrays, _record(binding, arrays, stats, start))
    _, lock = _read(source, states, rows, seal=None, replay=recover)
    return _publish(store.PRED, lock, source)


def frozen_predictions(source, *, replay):
    from scripts.v6_delivery_reply_inputs import tokenizer

    seal = committed(store.local(store.PRED))
    states = frozen_fit(source, replay=replay)
    codec = tokenizer()
    rows = _priors(codec)
    outputs, _ = _read(source, states, rows, seal=seal, replay=True)
    return rows, outputs, codec


def score(source, start, verify):
    if not verify:
        store.unused(store.SCORE)
    rows, outputs, codec = frozen_predictions(source, replay=verify)
    binding = _binding(source) | {"stage": "score", "predictions": sha(store.PRED)}
    from scripts import v6_copy_reply_score as grader

    result = grader.evaluate(rows, outputs, codec)
    if binding != _binding(store.signature()) | {"stage": "score", "predictions": sha(store.PRED)}:
        raise ValueError("Changed dependencies since forecast validation")
    store.rss()
    if verify:
        lock = committed(store.local(store.SCORE))
        store.check_cost(lock)
        if lock["binding"] != binding or lock["result"] != result or lock["promotion"] is not False:
            raise ValueError("Changed P63 grade")
        return store.SCORE, lock
    lock = {"binding": binding, "result": result, "promotion": False, **_cost(start)}
    store.publish(store.SCORE, lock)
    return store.SCORE, lock


def main(argv=None):
    cli = argparse.ArgumentParser()
    names = cli.add_mutually_exclusive_group(required=True)
    for name in ("fit", "predict", "score", "verify"):
        names.add_argument("--" + name, action="store_true")
    cli.add_argument("--recover", action="store_true")
    args = cli.parse_args(argv)
    if args.recover and (args.score or args.verify):
        cli.error("Only the fit and forecast packets may be recovered")
    if any(os.environ.get(k) != "1" for k in THREADS) or os.environ.get("TOKENIZERS_PARALLELISM") != "false":
        raise RuntimeError("Expected one CPU thread")
    start = time.perf_counter()
    source = store.signature()
    if args.fit:
        path, lock = fit(source, start, args.recover)
    elif args.predict:
        path, lock = predict(source, start, args.recover)
    else:
        path, lock = score(source, start, args.verify)
    print("P63", path.name, digest(path), lock["seconds"], lock["peak_rss_bytes"], time.perf_counter() - start, store.rss())


if __name__ == "__main__":
    main()
