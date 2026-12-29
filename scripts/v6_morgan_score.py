from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import log_softmax

from scripts import v6_morgan as data
from scripts import v6_morgan_capture as run
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

CFG = data.SPEC["analysis"]
CLASSES = np.array([data.SPEC["labels"][k] for k in CFG["restricted_class_order"]])
BANDS = ("accuracy", "nll", "open", "activation", "valence")
TALKERS = 6


def metrics(x, y):
    if (
        not y.size
        or y.ndim != 1
        or y.dtype.kind not in "iu"
        or y.min() < 0
        or y.max() > 3
        or x.shape != (3, 8, len(y), 8)
        or x.dtype.kind != "f"
        or not np.isfinite(x).all()
    ):
        raise ValueError("Unpaired or nonfinite scores")
    restricted = x[..., CLASSES].astype(np.float64)
    ll = log_softmax(restricted, axis=-1)
    p = np.exp(ll)
    nll = -np.take_along_axis(ll, y[None, None, :, None], axis=-1)[..., 0]
    return {
        "accuracy": restricted.argmax(-1) == y,
        "nll": nll,
        "open": x.argmax(-1) == CLASSES[y],
        "activation": (p[..., 0] + p[..., 1] >= p[..., 2] + p[..., 3]) == (y < 2),
        "valence": (p[..., 1] + p[..., 3] > p[..., 0] + p[..., 2]) == (y % 2 == 1),
        "seed_ensemble": p.mean(0).argmax(-1) == y,
        "choice": restricted.argmax(-1),
    }


def grouped(values, group, n):
    if (
        group.ndim != 1
        or values.shape[-1] != len(group)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.unique(group), np.arange(n))
    ):
        raise ValueError("Missing or invalid group")
    return np.asarray([values[..., group == i].mean() for i in range(n)])


def talkers(values, actors):
    return grouped(values, actors, TALKERS)


def exact(d):
    if d.shape != (TALKERS,) or not np.isfinite(d).all():
        raise ValueError("Need six paired talker differences")
    signs = np.array(list(product((-1, 1), repeat=TALKERS)))
    return float((np.abs(signs @ d) >= abs(d.sum()) - 1e-12).mean())


def interval(d):
    p = CFG["confidence"]
    rng = np.random.default_rng(p["seed"])
    values = rng.choice(d, size=(p["draws"], len(d))).mean(1)
    return np.quantile(values, p["interval"]).tolist()


def comparison(a, b, actors):
    if a.shape != b.shape or a.ndim != 3 or a.shape[:2] != (3, 8):
        raise ValueError("Unpaired speech outputs")
    delta = a.astype(np.float64) - b
    d = talkers(delta, actors)
    subset = (d.sum() - d) / (len(d) - 1)
    return {
        "delta": float(d.mean()),
        "delta_by_talker": d.tolist(),
        "seed": delta.mean((1, 2)).tolist(),
        "exact_p": exact(d),
        "interval": interval(d),
        "drop_one_range": [float(subset.min()), float(subset.max())],
    }


def compare(model, other, actors):
    main = comparison(model["accuracy"], other["accuracy"], actors)
    secondary = {k: comparison(model[k], other[k], actors) for k in BANDS[1:]}
    rule = CFG["pass"]
    passes = (
        main["delta"] >= rule["minimum"]
        and main["exact_p"] <= rule["p_max"]
        and min(main["seed"]) > 0
        and secondary["nll"]["delta"] < 0
    )
    return main | {"secondary": secondary, "passes": bool(passes)}


def summary(x, actors, cue, y, turns):
    if (
        len(y) != data.N
        or turns.shape != (8, data.N)
        or turns.dtype.kind not in "iu"
        or actors.shape != y.shape
        or cue.shape != y.shape
        or any(
            not np.all(np.sort(turns[:, actors == a], axis=1) == np.arange(300))
            for a in range(TALKERS)
        )
    ):
        raise ValueError("Mismatched actor schedules")
    if not np.array_equal(np.bincount(12 * actors + 4 * cue + y), np.full(72, 25)):
        raise ValueError("Unbalanced target")
    values = metrics(x, y)
    correct = values["accuracy"]
    start = turns == 0
    packed = {k: float(values[k].mean()) for k in (*BANDS, "seed_ensemble")}
    matrix = np.bincount((4 * y + values["choice"]).ravel(), minlength=16).reshape(4, 4)
    return packed | {
        "accuracy_by_actor": talkers(correct, actors).tolist(),
        "nll_by_actor": talkers(values["nll"], actors).tolist(),
        "by_cue": grouped(correct, cue, 3).tolist(),
        "by_class": grouped(correct, y, 4).tolist(),
        "by_seed": correct.mean((1, 2)).tolist(),
        "draw_range": [float(f(correct.mean((0, 2)))) for f in (np.min, np.max)],
        "first": float(correct[:, start].mean()),
        "by_history_length": [
            float(correct[:, np.minimum(turns, 8) == k].mean()) for k in range(9)
        ],
        "confusion_including_replicates": matrix.tolist(),
    }


def gate(contrasts):
    if set(contrasts) != set(CFG["comparisons"]):
        raise ValueError("Missing speech contrast")
    passed = contrasts["guided_medium232"]["passes"]
    return {
        "primary": passed,
        "width": passed
        and contrasts["mv_speech"]["passes"]
        and contrasts["mv_continued"]["passes"],
        "history": passed and contrasts["empty"]["passes"] and contrasts["foreign"]["passes"],
    }


def audit(row, part):
    first = part["rounds"] == 0
    own, foreign, empty, repeated = row.transpose(1, 0, 2, 3, 4)
    if any(not np.array_equal(s[:, first], empty[:, first]) for s in (own, foreign)) or any(
        not (s == s[:, :1]).all() for s in (empty, repeated)
    ):
        raise ValueError("Future data or changing static predictions")


def results():
    sealed = committed(data.PRED)
    if run.predict(False) != sealed:
        raise ValueError("Replay must precede scoring")
    table = data.inventory()
    part = data.schedule(table)
    entries = [data.identify(n) for n in table.values()]
    data.balanced(entries)
    if data.identity(table) != committed(data.MANIFEST)["inputs"]:
        raise ValueError("Changed source order")
    actors, cue, y, _ = np.asarray(entries).T
    if not np.array_equal(actors, part["actors"]):
        raise ValueError("Misaligned talkers")
    models = {}
    contenders = {}
    for name in run.model_names():
        row = run.read(name, sealed["inputs"], sealed["arrays"][name])
        audit(row, part)
        models[name] = {}
        for i, key in enumerate(run.CONTROLS):
            values = row[:, i]
            models[name][key] = summary(values, actors, cue, y, part["rounds"])
            if key == "self" or name == "mv_wide":
                contenders[name if key == "self" else key] = metrics(values, y)
    main = contenders.pop("mv_wide")
    contrasts = {k: compare(main, v, actors) for k, v in contenders.items()}
    return {
        "plan": digest(data.PLAN),
        "manifest": digest(data.MANIFEST),
        "predictions": digest(data.PRED),
        "scorer": run.pool.sha(Path(__file__)),
        "clips": len(entries),
        "talkers": TALKERS,
        "replications": {"seeds": 3, "orders": 8},
        "classes": CFG["restricted_class_order"],
        "scope": data.SPEC["scope"],
        "source": data.SPEC["source"]["doi"],
        "margins": "mv_wide.self_minus_comparison.NLL_lower_is_better",
        "models": models,
        "contrasts": contrasts,
        "gate": gate(contrasts),
        "limitations": data.SPEC["source"]["limitations"],
        "promote": False,
    }


def main(verify):
    out = results()
    if verify:
        if committed(data.RESULT) != out:
            raise ValueError("Changed outcome")
    else:
        write_once(data.RESULT, out)
    print(out["clips"], out["gate"], digest(data.RESULT))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    main(cli.parse_args().verify)
