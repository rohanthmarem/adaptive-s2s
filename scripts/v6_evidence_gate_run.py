import argparse
import os
import time
from pathlib import Path

if __name__ == "__main__":
    for thread in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[thread] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np

from scripts import v6_copy_reply_training as teacher
from scripts import v6_evidence_gate as model
from scripts import v6_span_reply_run as run
from scripts.v6_span_reply_run import capture, committed, legacy, sha, store

PLAN = Path("experiments/encoder_v6/evidence_gate_plan.json")
PROTOCOL = "6d6eb48b93ca9c3984005f2b49590a69ff61a768c8a00a9a0c8bc18200c8f53c"
FIT = PLAN.with_name("evidence_gate_fit.json")
PRED = PLAN.with_name("evidence_gate_predictions.json")
SCORE = PLAN.with_name("evidence_gate_score.json")
STATE = store.ROOT / "evidence_gate" / "fit.npz"
FORECASTS = STATE.with_name("predictions.npz")
TREATMENTS = ("true", "permuted")
FILES = (
    "scripts/v6_evidence_gate.py",
    "scripts/v6_evidence_gate_run.py",
    "scripts/v6_evidence_gate_grade.py",
    "tests/test_v6_evidence_gate.py",
    "tests/test_v6_evidence_gate_run.py",
)
COLUMNS = tuple(f"{key}__{field}" for key in TREATMENTS for field in run.PREDICTIONS)


def binding(stage):
    if sha(store.local(PLAN)) != PROTOCOL:
        raise ValueError("Changed P77 protocol")
    plan = committed(PLAN)
    if plan["forecast"]["panels"] != capture.PANELS or plan["promotion"] is not False:
        raise ValueError("Changed P77 scope")
    for path, digest in plan["pins"].items():
        if sha(store.local(Path(path))) != digest:
            raise ValueError("P77 input drift")
    ref = {
        "study": "P77",
        "stage": stage,
        "protocol": PROTOCOL,
        "files": {path: sha(store.local(Path(path))) for path in FILES},
    }
    if stage in ("predict", "score"):
        ref["fit"] = sha(store.local(FIT))
    if stage == "score":
        ref["predictions"] = sha(store.local(PRED))
    return ref


def fit():
    a, b, _ = teacher.training()
    if (
        len(a),
        len(b),
        sum(not r.selected for r in a),
        sum(not r.selected for r in b),
    ) != (384, 384, 0, 128):
        raise ValueError("Unexpected P77 training allocation")
    gates, stats = model.train(a + b)
    return model.arrays(gates), stats


def fit_binding():
    spec = binding("fit")
    if (
        sha(store.local(FIT))
        == "1d196ff3f9e97a337b492d4fd4be674f05418fb5447158d5bda5b9d03671ec3d"
    ):
        spec["files"]["scripts/v6_evidence_gate_run.py"] = (
            "8ed993830f405b3a0f1376ce4e4b00b1116cadcfe66934a28c7e3cd0f90cb110"
        )
    return spec


def restore(replay):
    values, lock = store.read(
        STATE, ("true", "permuted", "vocab"), fit_binding(), committed(FIT)
    )
    if replay:
        fresh, stats = fit()
        if lock["stats"] != stats or store.fingerprint(fresh) != lock["arrays"]:
            raise ValueError("Gate refit mismatch")
    return model.restore(values)


def forecasts(state, gates, panels):
    tables = {}
    for name, priors in panels.items():
        spec = capture.layout(name, len(priors))
        for key in TREATMENTS:
            tables[key + "__" + name] = {
                field: np.full(
                    shape, -1 if field in ("operations", "sources") else 0, dtype=dtype
                )
                for field, (dtype, shape) in spec.items()
            }
        order = tuple(enumerate(capture.views(name)))
        for i, prior in enumerate(priors):
            for j, (arm, sign) in reversed(order) if i % 2 else order:
                visible = capture.legacy.swap(prior) if arm == "swap" else prior
                for key in TREATMENTS if (i + j) % 2 == 0 else reversed(TREATMENTS):
                    reply = model.generate(state, gates[key], visible, arm, sign)
                    capture.legacy._write(tables[key + "__" + name], (i, j), reply)
    return legacy._pack(tables)


def check_reply(a, b):
    if a.stopped != b.stopped or capture._trace(a) != capture._trace(b):
        raise ValueError("Evidence forecast trace changed")


def unpack_panel(arrays, key, name):
    return legacy._unpack(legacy._unpack(arrays, key), name)


def summary(arrays, panels):
    return {
        key: {
            name: capture.summary(name, unpack_panel(arrays, key, name), priors)
            for name, priors in panels.items()
        }
        for key in TREATMENTS
    }


def read_predictions(state, gates, panels, seal, original=None):
    arrays, lock = store.read(FORECASTS, COLUMNS, binding("predict"), seal)
    if summary(arrays, panels) != lock["stats"]:
        raise ValueError("Changed prediction order or costs")
    outcomes = {k: {} for k in TREATMENTS}
    for key, gate in gates.items():
        for name, priors in panels.items():
            table = unpack_panel(arrays, key, name)
            saved = capture.read_panel(state, name, table, priors, replay=False)
            if original is not None:
                for (arm, sign), replies in saved.items():
                    for i, (prior, reply) in enumerate(
                        zip(priors, replies, strict=True)
                    ):
                        visible = capture.legacy.swap(prior) if arm == "swap" else prior
                        check_reply(
                            reply, model.generate(state, gate, visible, arm, sign)
                        )
                        if gate.permits(visible):
                            check_reply(reply, original[name][arm, sign][i])
                        elif reply.selected or any(k != -1 for k in reply.sources):
                            raise ValueError("A null route used evidence")
            outcomes[key][name] = saved
    return outcomes, lock


def execute(stage):
    from scripts.v6_delivery_reply_inputs import tokenizer

    start = time.perf_counter()
    verify = stage == "replay"
    step = "score" if verify else stage
    spec = binding(step)
    if step == "fit":
        path = FIT
        store.unused(STATE, FORECASTS, FIT, PRED, SCORE)
        arrays, stats = fit()
        store.archive(STATE, arrays, legacy._record(spec, arrays, stats, start))
        values, lock = store.read(STATE, tuple(arrays), spec)
        model.restore(values)
    elif step == "predict":
        path = PRED
        store.unused(PRED, SCORE, FORECASTS)
        gates = restore(True)
        state, _ = run.frozen_fit(run.registration())
        panels = legacy._priors(tokenizer())
        arrays = forecasts(state, gates, panels)
        stats = summary(arrays, panels)
        store.archive(FORECASTS, arrays, legacy._record(spec, arrays, stats, start))
        _, lock = read_predictions(state, gates, panels, None)
    else:
        from scripts import v6_evidence_gate_grade as grade

        path = SCORE
        if not verify:
            store.unused(path)
        source = run.registration()
        gates = restore(True)
        state, reference = run.frozen_fit(source, replay=verify)
        codec = tokenizer()
        panels = legacy._priors(codec)
        old, _ = run._read(source, state, panels, committed(run.PRED), replay=True)
        original, _ = legacy._read(
            source["p63"], reference, panels, seal=committed(store.PRED), replay=True
        )
        outputs, _ = read_predictions(state, gates, panels, committed(PRED), old)
        results = grade.evaluate(source, panels, old, original, outputs, gates, codec)
        lock = {"binding": spec, "result": results, "promotion": False}
        if verify:
            saved = committed(path)
            store.check_cost(saved)
            if lock != {key: saved[key] for key in lock}:
                raise ValueError("P77 score replay failed")
        else:
            lock.update(legacy._cost(start))
    if spec != binding(step):
        raise ValueError("Changed gate inputs mid-stage")
    if not verify:
        store.publish(path, lock)
    print(stage, run.digest(path), round(time.perf_counter() - start, 2), store.rss())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("fit", "predict", "score", "replay"))
    execute(cli.parse_args().stage)
