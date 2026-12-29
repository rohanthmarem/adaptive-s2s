from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts import v6_morgan as data
from scripts import v6_morgan_capture as run
from scripts import v6_morgan_score as score
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

OUT = data.PLAN.with_name("morgan_errors.json")
CLASSES = score.CLASSES


def confusion(x, y):
    if (
        y.ndim != 1
        or not y.size
        or y.dtype.kind not in "iu"
        or y.min() != 0
        or y.max() != 3
        or not np.all(np.bincount(y) * 4 == len(y))
        or x.ndim != 4
        or x.shape[2:] != (len(y), 8)
        or not x.size
        or x.dtype.kind != "f"
        or not np.isfinite(x).all()
    ):
        raise ValueError("Unbalanced or misaligned intention scores")
    prediction = x.argmax(-1)
    closed = x[..., CLASSES].argmax(-1)
    displaced = (closed == y) & (prediction != CLASSES[y])
    if np.any(np.isin(prediction[displaced], CLASSES)):
        raise ValueError("The restricted decision changed between shared labels")

    def counts(mask):
        locations = (8 * y.astype(np.int64) + prediction)[mask]
        return np.bincount(locations, minlength=32).reshape(4, 8)

    matrix = counts(np.ones_like(prediction, bool))
    lost = counts(displaced)
    wide_hits = matrix[np.arange(4), CLASSES]
    narrow_hits = np.array([(closed[..., y == k] == k).sum() for k in range(4)])
    if not np.array_equal(wide_hits + lost.sum(1), narrow_hits):
        raise ValueError("Decision accounting does not close")
    calm = x[..., y == 3, 6]
    neutral = x[..., y == 3, 4]
    return {
        "clips": len(y),
        "replications": list(x.shape[:2]),
        "matrix": matrix.tolist(),
        "closed_hits": narrow_hits.tolist(),
        "open_hits": wide_hits.tolist(),
        "displaced": lost.tolist(),
        "calm_outranks_neutral": float((calm > neutral).mean() + 0.5 * (calm == neutral).mean()),
    }


def reconcile(c, original):
    n = c["clips"] * int(np.prod(c["replications"]))
    for key, field in (("accuracy", "closed_hits"), ("open", "open_hits")):
        if not abs(original[key] - sum(c[field]) / n) < 1e-12:
            raise ValueError("Diagnostic no longer matches the original score")


def delta(primary, other):
    if any(primary[key] != other[key] for key in ("clips", "replications")):
        raise ValueError("Cannot compare different panel shapes")
    n = primary["clips"] * int(np.prod(primary["replications"]))

    def difference(key):
        return np.subtract(primary[key], other[key])

    open_difference = difference("open_hits")
    closed_difference = int(difference("closed_hits").sum())
    penalty = difference("displaced").sum(0)
    if int(open_difference.sum() + penalty.sum()) != closed_difference:
        raise ValueError("Unreconciled accuracy change")
    return {
        "open": int(open_difference.sum()) / n,
        "closed": closed_difference / n,
        "by_intention": (open_difference / n).tolist(),
        "displacement_penalty": (penalty / n).tolist(),
    }


def results():
    sealed = committed(data.PRED)
    original = committed(data.RESULT)
    if (
        original["predictions"] != digest(data.PRED)
        or original["plan"] != digest(data.PLAN)
        or original["manifest"] != digest(data.MANIFEST)
    ):
        raise ValueError("Changed primary result inputs")
    table = data.inventory()
    part = data.schedule(table)
    entries = [data.identify(name) for name in table.values()]
    data.balanced(entries)
    actors, _, y, _ = np.asarray(entries).T
    if data.identity(table) != committed(data.MANIFEST)["inputs"] or not np.array_equal(
        actors, part["actors"]
    ):
        raise ValueError("Changing input table or speaker order")
    models = {}
    for arm in run.model_names():
        raw = run.read(arm, sealed["inputs"], sealed["arrays"][arm])
        score.audit(raw, part)
        result = confusion(raw[:, run.CONTROLS.index("self")], y)
        reconcile(result, original["models"][arm]["self"])
        models[arm] = result
    return {
        "scope": "posthoc_counts_previously_scored_fixed_self_context",
        "primary": digest(data.RESULT),
        "script": digest(Path(__file__)),
        "targets": original["classes"],
        "labels": list(run.AFFECT_LABELS),
        "rows_are_repeated_decisions": True,
        "unit": "clip",
        "models": models,
        "mv_wide_minus": {
            arm: delta(models["mv_wide"], row) for arm, row in models.items() if arm != "mv_wide"
        },
        "eligible": False,
    }


def main(verify):
    record = results()
    if verify:
        if record != committed(OUT):
            raise ValueError("Confusion counts did not reproduce")
    else:
        write_once(OUT, record)
    print(len(record["models"]), digest(OUT))


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--verify", action="store_true")
    main(args.parse_args().verify)
