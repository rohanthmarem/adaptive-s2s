from pathlib import Path

import numpy as np

from scripts import run_v6_speaker as run
from scripts import v6_exits_score as earlier
from scripts import v6_listener_score as reference
from scripts import v6_speaker_eval as out
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

POLICY = run.SPEC["analysis"]
RESULT = run.PLAN.with_name("speaker_test.json")


def expected():
    arms = sorted({x for pair in POLICY["compare"] for x in pair})
    return {key: [f"{key}.{seed}" for seed in run.SPEC["base"]["seeds"]] for key in arms}


def required(table):
    names = [k for group in expected().values() for k in group]
    if set(names) - set(table):
        raise ValueError("Missing comparisons")
    return {key: table[key] for key in names}


def design():
    manifest = out.verified()
    locks, models = earlier.design()
    if set(models) & set(manifest["models"]):
        raise ValueError("Duplicate condition")
    models.update({key: run.ROOT / manifest["job"] for key in manifest["models"]})
    return locks | {str(out.LOCK): digest(out.LOCK), str(run.PLAN): digest(run.PLAN)}, required(
        models
    )


def criteria(effects):
    cfg = run.SPEC["gate"]
    result = {}
    for reference_name in cfg["comparators"]:
        change = effects["speaker-" + reference_name]["equal_domain"]["listener_ce"]
        result[reference_name + "_minimum_gain"] = change["delta"] <= -cfg["observed_gain_gte"]
        result[reference_name + "_interval"] = change["ci"][1] < cfg["upper_below"]
    result["small_reference"] = (
        effects["speaker-" + cfg["measured_no_worse_than"]]["equal_domain"]["listener_ce"]["delta"]
        <= 0
    )
    full = effects["speaker-" + cfg["majority_relative_to"]]
    for domain in cfg["majority_on"]:
        result[domain + "_retained"] = (
            full[domain]["majority_accuracy"]["delta"]
            >= -cfg["largest_allowed_classification_drop"]
        )
    return result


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
        if len(values) != len(run.SPEC["base"]["seeds"]):
            raise ValueError("Incorrect seed denominator")
        means[group] = {d: reference.average([s[d] for s in values]) for d in speakers}
    effects = {
        a + "-" + b: reference.contrasts(means[a], means[b], draws) for a, b in POLICY["compare"]
    }
    checks = criteria(effects)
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
