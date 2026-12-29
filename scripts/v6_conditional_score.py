from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import v6_conditional as study
from scripts import v6_innovation_listener_score as prior
from scripts import v6_morgan_errors as errors
from scripts import v6_morgan_score as grader
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

pool = study.pool
reader = pool.study.ref
rules = study.PLAN["analysis"]
reference = "guided_medium232"
historical = ("mv_wide", reference)


def gate(rows, listening):
    names = {*historical, "speech", "continued"}
    if not names.issubset(rows) or not names.issubset(listening):
        raise ValueError("Missing comparisons")

    def passes(key):
        change = rows[key]["open"]
        return (
            change["delta"] >= rules["morgan_required"][0]["min_gain"]
            and change["exact_p"] <= rules["max_p"]
            and listening[key]["equal_domain"]["listener_ce"]["delta"]
            <= rules["listener_maximum_ce_increase_vs_mv_wide"]
        )

    seeds = rows["mv_wide"]["open"]["seed"]
    primary = (
        passes("mv_wide")
        and len(seeds) == 3
        and all(v > 0 for v in seeds)
        and rows[reference]["open"]["delta"] >= rules["morgan_required"][1]["min_gain"]
        and rows["mv_wide"]["accuracy"]["delta"] >= rules["minimum_delta_restricted"]
    )
    return {
        "primary": bool(primary),
        "width": bool(primary and passes("continued") and passes("speech")),
    }


def read(path, seal):
    if digest(path) != seal["sha"]:
        raise ValueError("Changed score file")
    with np.load(path, allow_pickle=False) as f:
        if f.files != ["logits"]:
            raise ValueError("Unexpected arrays")
        z = f["logits"]
    if (
        list(z.shape) != seal["shape"]
        or z.dtype != np.float32
        or z.ndim != 5
        or z.shape[:2] != (3, 4)
        or z.shape[-1] != 8
        or not z.size
        or not np.isfinite(z).all()
    ):
        raise ValueError("Invalid score shape or values")
    return z


def compare(main, other, actors):
    return {k: grader.comparison(main[k], other[k], actors) for k in grader.BANDS}


def variants(record, domain):
    for name in study.ARMS:
        z = read(study.path_for(name, domain), record["arrays"][name][domain])
        yield name, z


def selected(name, row):
    for kind, values in zip(study.CFG["names"], row.swapaxes(0, 1), strict=True):
        if kind == "self":
            yield name, values
        elif name == "wide":
            yield kind, values


def transfer(record):
    data = grader.data
    sealed = committed(data.PRED)
    original = committed(data.RESULT)
    if (
        original["predictions"] != digest(data.PRED)
        or tuple(study.CFG["names"]) != grader.run.CONTROLS
    ):
        raise ValueError("Changed transfer membership or controls")
    table = data.inventory()
    schedule = data.schedule(table)
    entries = [data.identify(n) for n in table.values()]
    data.balanced(entries)
    if data.identity(table) != committed(data.MANIFEST)["inputs"]:
        raise ValueError("Changed transfer labels")
    actors, cue, y, _ = np.asarray(entries).T
    if not np.array_equal(actors, schedule["actors"]):
        raise ValueError("Different talker order")
    models = {}
    outcomes = {}
    detail = {}

    def consume(name, row):
        grader.audit(row, schedule)
        for key, values in selected(name, row):
            s = grader.summary(values, actors, cue, y, schedule["rounds"])
            if key in historical and s != original["models"][key]["self"]:
                raise ValueError("Historical transfer accuracy changed")
            detail[key] = errors.confusion(values, y)
            errors.reconcile(detail[key], s)
            models[key] = s
            outcomes[key] = grader.metrics(values, y)

    for name, row in variants(record, "morgan"):
        consume(name, row)
    for name in historical:
        consume(name, grader.run.read(name, sealed["inputs"], sealed["arrays"][name]))
    main = outcomes.pop("wide")
    return {
        "scores": models,
        "confusion": detail,
        "contrasts": {k: compare(main, v, actors) for k, v in outcomes.items()},
        "clips": len(y),
        "talkers": len(np.unique(actors)),
        "orders": 8,
        "seeds": 3,
    }


def listening(parts, record):
    pops, _ = reader.metrics.depth.populations()
    previous = committed(pool.PRED)
    base = committed(reader.PRED)
    original = committed(pool.OUT)
    if previous["trajectory"] != base["trajectory"] or original["packet"] != pool.sha(pool.PRED):
        raise ValueError("Different actor history")
    raw = {}
    stress = {}
    rng = np.random.default_rng(reader.PLAN["seed"])
    draws = {}
    for domain in study.bank.DOMAINS:
        pop = pops[domain]
        if not np.array_equal(pop.actors.astype(str), parts[domain]["actors"]):
            raise ValueError("Changed listener actor order")
        draws[domain] = reader.metrics.Resample(pop.actors, rng, reader.PLAN["repeats"])
        positions = parts[domain]["self"]
        values = {}
        for name, row in variants(record, domain):
            values.update(selected(name, row))
        prev = read(study.fit.path_for("wide", domain), previous["arrays"]["wide"][domain])
        values["mv_wide"] = prev[:, study.CFG["names"].index("self")]
        old = prior.read(
            reader.path_for(reference, domain), base["arrays"][reference][domain], positions
        )
        values[reference] = old[:, reader.CONDITIONS.index("self")]
        for key, array in values.items():
            reduced, checks = reader.reduce_predictions(domain, pop, positions, array)
            raw.setdefault(key, {})[domain] = reduced
            stress.setdefault(key, {})[domain] = checks
    scores = {k: reader.metrics.summarize(v) for k, v in raw.items()}
    for key, name in (("mv_wide", "wide.self"), (reference, reference + ".self")):
        if (
            scores[key] != original["single"]["scores"][name]
            or stress[key] != original["single"]["stress"][name]
        ):
            raise ValueError("Historical listener accuracy changed")
    main = raw.pop("wide")
    return {
        "scores": scores,
        "stress": stress,
        "support": previous["trajectory"],
        "contrasts": {k: reader.metrics.contrasts(main, v, draws) for k, v in raw.items()},
    }


def score():
    record = committed(study.PRED)
    parts = study.fit.src.prior.panel(False)
    if study.predictions(parts) != record:
        raise ValueError("Captured predictions did not replay")
    listener = listening(parts, record)
    morgan = transfer(record)
    if set(listener["scores"]) != set(morgan["scores"]):
        raise ValueError("Inconsistent comparisons")
    return {
        "plan": pool.sha(study.SPEC),
        "reader": pool.sha(Path(__file__)),
        "previous": [pool.sha(p) for p in (pool.OUT, grader.data.RESULT)],
        "packet": pool.sha(study.PRED),
        "primary": rules["primary"],
        "morgan": morgan,
        "listener": listener,
        "exploratory": True,
        "gate": gate(morgan["contrasts"], listener["contrasts"]),
        "promote": False,
    }


def main(verify):
    result = score()
    if verify:
        if result != committed(study.OUT):
            raise ValueError("Scores differ from recorded values")
    else:
        write_once(study.OUT, result)
    print(result["gate"], digest(study.OUT), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    torch.set_num_threads(1)
    main(cli.parse_args().verify)
