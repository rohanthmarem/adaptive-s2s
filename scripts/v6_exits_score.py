from pathlib import Path

import numpy as np

from scripts import run_v6_exits as run
from scripts import v6_exits_report as out
from scripts import v6_listener_score as reference
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

POLICY = run.SPEC["analysis"]
RESULT = run.PLAN.with_name("exits_test.json")


def new_models():
    return [
        out.expanded(name, d)
        for parent in run.SPEC["studies"]
        for name in run.names(parent)
        for d in run.DEPTHS
    ]


def gate(primary, full):
    bounds = POLICY["gate"]
    effect = primary["equal_domain"]["listener_ce"]
    return {
        "primary_mean": effect["delta"] <= bounds["largest_delta"],
        "interval": effect["ci"][1] < bounds["upper_ci"],
        "lower_in_all": all(primary[d]["listener_ce"]["delta"] < 0 for d in reference.DOMAINS),
        "full_depth_noninferior": full["equal_domain"]["listener_ce"]["ci"][1]
        <= bounds["full_depth_noninferiority_upper"],
        "retained_majority": all(
            full[d]["majority_accuracy"]["delta"] >= bounds["majority_floor"]
            for d in reference.DOMAINS
        ),
    }


def design():
    existing = out.prior.verified()
    path = out.prior.train.ROOT / existing["job"]
    names = [k for k in out.prior.names() if k == out.prior.BASE or k.startswith("mixed.")]
    roots = {k: path for k in names}
    locks = {str(out.prior.LOCK): digest(out.prior.LOCK)}
    for parent in run.SPEC["studies"]:
        manifest = out.verified(parent)
        lock = out.prediction_lock(parent)
        locks[str(lock)] = digest(lock)
        roots.update({k: run.ROOT / manifest["job"] for k in manifest["models"]})
    if (
        set(roots) != set(names + new_models())
        or tuple(POLICY["equal_weight"]) != reference.DOMAINS
    ):
        raise ValueError("Missing conditions or changed domains")
    return locks, roots


def report():
    locks, roots = design()
    pop, german = reference.targets(committed(out.inputs.LOCK))
    speakers = {k: v.actors for k, v in pop.items()} | {"emodb": german[2]}
    rng = np.random.default_rng(POLICY["seed"])
    draws = {
        d: reference.Resample(labels, rng, POLICY["repeats"]) for d, labels in speakers.items()
    }
    evaluations = {}
    grouped = {}
    for name, root in roots.items():
        scores, stats = reference.evaluate(root, pop, german, name)
        evaluations[name] = {"metrics": reference.summarize(scores), "auxiliary": stats}
        grouped.setdefault(name.rsplit(".", 1)[0], []).append(scores)
    means = {}
    for group, values in grouped.items():
        if len(values) != (1 if group == out.prior.BASE else len(run.SPEC["seed_order"])):
            raise ValueError("Incorrect seed denominator")
        means[group] = {d: reference.average([s[d] for s in values]) for d in speakers}
    effects = {
        a + "-" + b: reference.contrasts(means[a], means[b], draws) for a, b in POLICY["compare"]
    }
    a, b = POLICY["primary"]
    keep = POLICY["gate"]["minimum_majority_reference"]
    checks = gate(effects[f"{a}-{b}"], effects[f"{a}-{keep}"])
    return {
        "inputs": locks,
        "program": digest(Path(__file__)),
        "metric": digest(Path(reference.__file__)),
        "cohort": {k: {"speakers": len(np.unique(u)), "rows": len(u)} for k, u in speakers.items()},
        "runs": evaluations,
        "means": {k: reference.summarize(v) for k, v in means.items()},
        "effects": effects,
        "criteria": checks,
        "passes": all(checks.values()),
        "published_default": False,
    }


if __name__ == "__main__":
    write_once(RESULT, report())
