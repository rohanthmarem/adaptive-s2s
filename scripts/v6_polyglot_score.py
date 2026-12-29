import argparse
from pathlib import Path

import numpy as np

from scripts import v6_polyglot_mix as mix


def check_support(pops, parts, domains, rule):
    if (
        len(set(domains)) != rule["domains"]
        or set(domains) != set(parts)
        or set(domains) != set(pops)
        or sum(len(pops[d].actors) for d in domains) != rule["clips"]
        or sum(len(np.unique(pops[d].actors)) for d in domains) != rule["speakers"]
        or any(not np.array_equal(pops[d].actors.astype(str), parts[d]["actors"]) for d in domains)
    ):
        raise ValueError("Different listener sample or speaker order")


def check_baseline(record, old, prior, reader, packet):
    if (
        record["baseline"] != packet
        or prior["packet"] != packet
        or prior["reader"] != reader
        or record["trajectory"] != old["trajectory"]
        or old["trajectory"] != prior["support"]
    ):
        raise ValueError("Changed baseline lineage or recording order")


def evaluate(points, checks, samples, original, metrics, domains, names, repeats):
    conditions = mix.conditions(names)
    for panel in (points, checks):
        if set(panel) != set(conditions) or any(set(d) != set(domains) for d in panel.values()):
            raise ValueError("Incomplete multilingual listener results")
    scores = {key: metrics.summarize(points[key]) for key in conditions}
    if any(
        original["scores"][k] != scores[k] or original["stress"][k] != checks[k]
        for k in mix.REFERENCE
    ):
        raise ValueError("Changed prior speaker estimates")
    rows = {
        k: metrics.contrasts(points[mix.PRIMARY], points[k], samples)
        for k in mix.comparisons(names)
    }
    return {
        "gate": mix.gates(rows, domains, names, repeats),
        "scores": scores,
        "stress": checks,
        "contrasts": rows,
    }


def methods(parts, record, old, fit, base):
    for arm in mix.ARMS:
        for d in base.fit.DOMAINS:
            array = base.load(fit.path_for(arm, d), record["arrays"][arm][d])
            for key, values in zip(base.fit.CFG["names"], array.swapaxes(0, 1), strict=True):
                yield f"{arm}.{key}", d, values
    for key, d, values in base.methods(parts, old):
        if key in mix.REFERENCE:
            yield key, d, values


def score():
    from scripts import v6_gated_score as base
    from scripts import v6_polyglot_reader as fit
    from scripts.v6_rav_ratings_data import committed

    pool = fit.pool
    pool.parity.native_cpu()
    record = committed(pool.PRED)
    parts = base.fit.prior.src.prior.panel(False)
    if fit.predictions(base.fit, parts) != record:
        raise ValueError("Failed label-free replay")
    old = committed(base.pool.PRED)
    prior = committed(base.pool.OUT)
    sha = base.pool.sha
    check_baseline(record, old, prior, sha(Path("scripts/v6_gated_score.py")), sha(base.pool.PRED))
    ref = base.ref
    domains = base.fit.DOMAINS
    populations, _ = ref.metrics.depth.populations()
    check_support(populations, parts, domains, mix.PLAN["metrics"])
    rng = np.random.default_rng(ref.PLAN["seed"])
    repeats = ref.PLAN["repeats"]
    samples = {d: ref.metrics.Resample(populations[d].actors, rng, repeats) for d in domains}
    panels = {"single": {}, "ensemble": {}}
    audits = {mode: {} for mode in panels}
    for key, d, values in methods(parts, record, old, fit, base):
        if d in panels["single"].get(key, {}):
            raise ValueError("Duplicate listener estimates")
        results = base.earlier.reduce_both(d, populations[d], parts[d]["self"], values)
        for mode, (points, checks) in results.items():
            panels[mode].setdefault(key, {})[d] = points
            audits[mode].setdefault(key, {})[d] = checks
    return {
        mode: evaluate(
            points,
            audits[mode],
            samples,
            prior[mode],
            ref.metrics,
            domains,
            base.fit.CFG["names"],
            repeats,
        )
        for mode, points in panels.items()
    } | {
        "primary": mix.PRIMARY,
        "exploratory": True,
        "plan": sha(pool.SPEC),
        "reader": sha(Path("scripts/v6_polyglot_score.py")),
        "packet": sha(pool.PRED),
        "prior": sha(base.pool.OUT),
        "support": record["trajectory"],
    }


if __name__ == "__main__":
    from scripts.v6_cache import digest
    from scripts.v6_nv_hold import write_once
    from scripts.v6_polyglot_pool import OUT
    from scripts.v6_rav_ratings_data import committed

    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    report = score()
    if args.verify:
        if committed(OUT) != report:
            raise ValueError("Changed listener evidence")
    else:
        write_once(OUT, report)
    print(report["single"]["gate"], digest(OUT), flush=True)
