from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import v6_gated_morgan as study
from scripts import v6_morgan_score as prior
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

CFG = study.protocol()["analysis"]
data = study.data
legacy = study.legacy


def gate(rows):
    if set(rows) != set(CFG["comparisons"]) or any(
        type(r["passes"]) is not bool
        or not np.isfinite([r["delta"], r["secondary"]["open"]["delta"]]).all()
        for r in rows.values()
    ):
        raise ValueError("Incomplete registered comparisons")
    main = rows["mv_wide"]
    safe = bool(main["secondary"]["open"]["delta"] >= 0)
    passed = main["passes"] and safe
    return {
        "passed": passed,
        "restricted": main["passes"],
        "unrestricted": safe,
        "history": passed and rows["empty"]["passes"] and rows["foreign"]["passes"],
        "depth": passed and rows["shallow"]["passes"],
        "adaptation": passed and rows["raw"]["passes"],
        "causal_scale": False,
    }


def unrestricted(x, y):
    if (
        y.ndim != 1
        or y.dtype.kind not in "iu"
        or not np.array_equal(np.unique(y), np.arange(4))
        or x.shape != (3, 8, len(y), 8)
        or x.dtype != np.float32
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected all target labels and eight-class output scores")
    decisions = x.argmax(-1)
    counts = np.stack([np.bincount(decisions[:, :, y == k].ravel(), minlength=8) for k in range(4)])
    hits = counts[np.arange(4), prior.CLASSES]
    return {
        "indices": prior.CLASSES.tolist(),
        "counts": counts.tolist(),
        "accuracy": (hits / counts.sum(axis=1)).tolist(),
        "mean": float(hits.sum() / counts.sum()),
    }


def check_baseline(previous, models):
    expected = set(legacy.model_names())
    if (
        set(previous["models"]) != expected
        or set(models) != expected | set(study.fit.ARMS)
        or any(previous["models"][k] != models[k] for k in expected)
    ):
        raise ValueError("Earlier Morgan result did not replay")


def results():
    sealed = committed(study.PRED)
    previous = committed(data.PRED)
    if (
        CFG["pass"] != prior.CFG["pass"]
        or CFG["confidence"] != prior.CFG["confidence"]
        or study.predict(False) != sealed
        or legacy.predict(False) != previous
    ):
        raise ValueError("Replay both prediction sets before scoring")
    table = data.inventory()
    part = data.schedule(table)
    entries = [data.identify(n) for n in table.values()]
    data.balanced(entries)
    actors, cue, y, _ = np.asarray(entries).T
    if data.identity(table) != committed(data.MANIFEST)["inputs"] or not np.array_equal(
        actors, part["actors"]
    ):
        raise ValueError("Changed Morgan order")
    models = {}
    open_table = {}
    contenders = {}
    for owner, packet in [(legacy, previous), (study, sealed)]:
        for name, checksum in packet["arrays"].items():
            if name in models:
                raise ValueError("Repeated model name")
            row = owner.read(name, packet["inputs"], checksum)
            prior.audit(row, part)
            models[name] = {}
            open_table[name] = {}
            for i, key in enumerate(legacy.CONTROLS):
                values = row[:, i]
                models[name][key] = prior.summary(values, actors, cue, y, part["rounds"])
                open_table[name][key] = unrestricted(values, y)
                if key == "self" or name == "gated":
                    contenders[name if key == "self" else key] = prior.metrics(values, y)
    check_baseline(committed(data.RESULT), models)
    main = contenders.pop("gated")
    contrasts = {k: prior.compare(main, other, actors) for k, other in contenders.items()}
    return {
        "protocol": digest(study.PLAN),
        "predictions": digest(study.PRED),
        "reference": digest(data.RESULT),
        "implementation": study.pool.sha(Path(__file__).resolve().relative_to(Path.cwd())),
        "clips": len(y),
        "actors": prior.TALKERS,
        "orders": 8,
        "fits": 3,
        "classes": CFG["restricted_class_order"],
        "scope": study.protocol()["scope"],
        "margins": "gated.self_minus_other_nll_lower_is_better",
        "models": models,
        "all_eight": open_table,
        "contrasts": contrasts,
        "gate": gate(contrasts),
        "promote": False,
    }


def main(verify):
    outcome = results()
    if verify:
        if committed(study.RESULT) != outcome:
            raise ValueError("Different Morgan result on replay")
    else:
        write_once(study.RESULT, outcome)
    print(outcome["clips"], outcome["gate"], digest(study.RESULT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    torch.set_num_threads(1)
    main(parser.parse_args().verify)
