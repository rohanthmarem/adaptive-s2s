from __future__ import annotations

import argparse
import os
import time
from pathlib import Path


THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
if __name__ == "__main__":
    for key in THREADS:
        os.environ[key] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

from scripts import v6_copy_reply_run as legacy
from scripts import v6_copy_reply_store as store
from scripts import v6_span_reply as model
from scripts import v6_span_reply_capture as capture
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed


PROTOCOL = "b2c19a4c4aa0e8d4ec86dc4822a486c30fdf61a5887996745901d76e9639c00f"
PLAN = Path("experiments/encoder_v6/span_reply_plan.json")
FIT = PLAN.with_name("span_reply_fit.json")
PRED = PLAN.with_name("span_reply_predictions.json")
SCORE = PLAN.with_name("span_reply_score.json")
STATE = Path("out/encoder_v6/span_reply/state.npz")
FORECASTS = STATE.with_name("predictions.npz")
FILES = (
    "scripts/v6_span_reply_lattice.py", "scripts/v6_span_reply.py", "scripts/v6_span_reply_fit.py",
    "scripts/v6_span_reply_capture.py", "scripts/v6_span_reply_run.py", "scripts/v6_span_reply_score.py",
    "tests/test_v6_span_reply.py", "tests/test_v6_span_reply_stages.py",
)
PREDICTIONS = tuple(
    f"{name}__{k}" for name, count in capture.PANELS.items() for k in capture.layout(name, count)
)


def registration():
    if sha(store.local(PLAN)) != PROTOCOL:
        raise ValueError("Changed P73 protocol")
    plan = committed(PLAN)
    pins = plan["antecedents"]
    original = store.signature()
    if (
        plan["promotion"] is not False or plan["capture"]["panels"] != capture.PANELS
        or original["plan"] != pins["plan"] or sha(store.local(store.FIT)) != pins["fit"]
    ):
        raise ValueError("Changed P73 scope or P63 input")
    return {
        "protocol": PROTOCOL, "files": {path: sha(store.local(Path(path))) for path in FILES},
        "p63": original, "antecedents": pins,
    }


def binding(source, stage):
    result = {"study": "P73", "stage": stage, **source}
    if stage in ("forecast", "score"):
        result["fit_sha"] = sha(store.local(FIT))
    if stage == "score":
        result["forecast_sha"] = sha(store.local(PRED))
        for key, path in (("predictions", store.PRED), ("score", store.SCORE)):
            if sha(store.local(path)) != source["antecedents"][key]:
                raise ValueError("Changed P63 reference")
    return result


def publish(path, lock):
    if binding(registration(), lock["binding"]["stage"]) != lock["binding"]:
        raise ValueError("Dependencies changed mid-stage")
    store.rss()
    store.publish(path, lock)
    return path, lock


def fit(source, start, recover):
    from scripts import v6_span_reply_fit as trainer

    store.unused(FIT, PRED, FORECASTS, SCORE)
    if not recover:
        store.unused(STATE)
    spec = binding(source, "fit")
    legacy.frozen_fit(source["p63"])
    arrays, stats = trainer.fit()
    if not recover:
        store.archive(STATE, arrays, legacy._record(spec, arrays, stats, start))
    restored, lock = store.read(STATE, model.PAYLOAD, spec)
    model.restore(restored)
    if store.fingerprint(arrays) != lock["arrays"] or lock["stats"] != stats:
        raise ValueError("Inconsistent span fit")
    return publish(FIT, lock)


def frozen_fit(source, *, replay=False):
    original = legacy.frozen_fit(source["p63"])
    arrays, lock = store.read(STATE, model.PAYLOAD, binding(source, "fit"), committed(store.local(FIT)))
    if replay:
        from scripts import v6_span_reply_fit as trainer

        fresh, stats = trainer.fit()
        if store.fingerprint(fresh) != lock["arrays"] or stats != lock["stats"]:
            raise ValueError("Span fit replay failed")
    return model.State(model.restore(arrays), original["contrast"]), original


def load():
    return frozen_fit(registration())[0]


def _read(source, state, priors, seal, *, replay):
    arrays, lock = store.read(FORECASTS, PREDICTIONS, binding(source, "forecast"), seal)
    outputs, stats = {}, {}
    for name, rows in priors.items():
        table = legacy._unpack(arrays, name)
        outputs[name] = capture.read_panel(state, name, table, rows, replay=replay)
        stats[name] = capture.summary(name, table, rows)
    if stats != lock["stats"]:
        raise ValueError("Forecast timing or history order changed")
    return outputs, lock


def predict(source, start, recover):
    from scripts.v6_delivery_reply_inputs import tokenizer

    store.unused(PRED, SCORE)
    if not recover:
        store.unused(FORECASTS)
    spec = binding(source, "forecast")
    state, _ = frozen_fit(source)
    priors = legacy._priors(tokenizer())
    if not recover:
        tables, stats = {}, {}
        for name, rows in priors.items():
            tables[name] = capture.predict_panel(state, name, rows)
            stats[name] = capture.summary(name, tables[name], rows)
            store.rss()
        arrays = legacy._pack(tables)
        store.archive(FORECASTS, arrays, legacy._record(spec, arrays, stats, start))
    _, lock = _read(source, state, priors, None, replay=recover)
    return publish(PRED, lock)


def score(source, start, verify):
    from scripts.v6_delivery_reply_inputs import tokenizer

    if not verify:
        store.unused(SCORE)
    spec = binding(source, "score")
    seal = committed(store.local(PRED))
    state, original = frozen_fit(source, replay=verify)
    codec = tokenizer()
    rows = legacy._priors(codec)
    outputs, _ = _read(source, state, rows, seal, replay=True)
    old, _ = legacy._read(source["p63"], original, rows, seal=committed(store.local(store.PRED)), replay=True)
    from scripts import v6_span_reply_score as grader

    result = grader.evaluate(rows, outputs, old, codec)
    store.rss()
    if verify:
        lock = committed(store.local(SCORE))
        store.check_cost(lock)
        if (
            spec != binding(registration(), "score") or lock["binding"] != spec
            or lock["result"] != result or lock["promotion"] is not False
        ):
            raise ValueError("P73 grade replay mismatch")
        return SCORE, lock
    return publish(SCORE, {"binding": spec, "result": result, "promotion": False, **legacy._cost(start)})


def main(argv=None):
    cli = argparse.ArgumentParser()
    stages = cli.add_mutually_exclusive_group(required=True)
    for step in ("fit", "predict", "score", "verify"):
        stages.add_argument("--" + step, action="store_true")
    cli.add_argument("--recover", action="store_true")
    args = cli.parse_args(argv)
    if args.recover and not (args.fit or args.predict):
        cli.error("Recovery requires a completed private fit or forecast")
    if any(os.environ.get(k) != "1" for k in THREADS) or os.environ.get("TOKENIZERS_PARALLELISM") != "false":
        raise RuntimeError("Expected a single CPU thread")
    start = time.perf_counter()
    source = registration()
    if args.fit:
        path, lock = fit(source, start, args.recover)
    elif args.predict:
        path, lock = predict(source, start, args.recover)
    else:
        path, lock = score(source, start, args.verify)
    print("P73", path.name, digest(path), lock["seconds"], lock["peak_rss_bytes"], time.perf_counter() - start, store.rss())


if __name__ == "__main__":
    main()
