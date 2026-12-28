from pathlib import Path

import numpy as np

from scripts import v6_exits_merge as merge
from scripts import v6_exits_score as paired
from scripts import v6_listener_score as reference
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

SPEC = merge.SPEC
RESULT = merge.PLAN.with_name("merge_test.json")


def comparisons():
    pairs = []
    for parent in SPEC["parents"]:
        for depth in SPEC["depths"]:
            key = f"{parent}.both.{depth}"
            for mode in SPEC["modes"]:
                other = f"{parent}.{mode}.{depth}"
                pairs.extend(
                    [
                        (other, other + ".mean"),
                        (key, other + ".mean"),
                        (key, other + "." + str(SPEC["deployment_seed"])),
                    ]
                )
            pairs.append((key, f"{parent}.ensemble.{depth}"))
            for name in ["mixed.matched", "mixed.grown"]:
                pairs.append((key, name + ".mean"))
            if depth != 12:
                pairs.append((key, f"{parent}.both.12"))
    for variant in SPEC["variants"]:
        for depth in SPEC["depths"]:
            pairs.append((f"wide.{variant}.{depth}", f"continued.{variant}.{depth}"))
    return pairs


def gate(effects):
    rules = SPEC["gate"]
    key, other = SPEC["primary"]
    primary = effects[f"{key}-{other}"]
    cross = primary["equal_domain"]["listener_ce"]

    def diff(name):
        return effects[f"{key}-{name}"]["equal_domain"]["listener_ce"]["delta"]

    return {
        "primary_mean": cross["delta"] <= rules["primary_at_most"],
        "interval": cross["ci"][1] < rules["primary_ci_high_below"],
        "all_domains": all(primary[d]["listener_ce"]["delta"] < 0 for d in reference.DOMAINS),
        "majority_floor": all(
            primary[d]["majority_accuracy"]["delta"] >= -rules["maximum_majority_drop_each"]
            for d in reference.DOMAINS
        ),
        "over_other_width": diff("continued.both.12") <= -rules["required_other_width_gain"],
        "over_smaller_reference": diff("mixed.matched.mean")
        <= -rules["required_mixed_matched_gain"],
        "near_ensemble": diff("wide.ensemble.12") <= rules["against_ensemble_ce_max"],
    }


def report():
    proof = committed(merge.PREDICTIONS)
    if proof != merge.inventory():
        raise ValueError("Sealed predictions changed")
    locks, roots = paired.design()
    locks[str(merge.PREDICTIONS)] = digest(merge.PREDICTIONS)
    names = {k: merge.ROOT for k in proof["models"]}
    if names.keys() & roots.keys() or tuple(SPEC["equal_domains"]) != reference.DOMAINS:
        raise ValueError("Changed score conditions")
    pop, german = reference.targets(committed(merge.out.inputs.LOCK))
    speakers = {k: v.actors for k, v in pop.items()} | {"emodb": german[2]}
    rng = np.random.default_rng(SPEC["bootstrap_seed"])
    draws = {
        d: reference.Resample(labels, rng, SPEC["bootstraps"]) for d, labels in speakers.items()
    }
    scores = {}
    groups = {}
    for name, root in (roots | names).items():
        if name == merge.out.prior.BASE:
            continue
        result, _ = reference.evaluate(root, pop, german, name)
        scores[name] = result
        if name in roots:
            groups.setdefault(name.rsplit(".", 1)[0], []).append(name)
    for key, rows in groups.items():
        if {k.rsplit(".", 1)[1] for k in rows} != set(map(str, SPEC["seeds"])):
            raise ValueError("Changed baseline seeds")
        scores[key + ".mean"] = {
            d: reference.average([scores[r][d] for r in rows]) for d in speakers
        }
    effects = {
        a + "-" + b: reference.contrasts(scores[a], scores[b], draws) for a, b in comparisons()
    }
    checks = gate(effects)
    return {
        "locks": locks,
        "program": digest(Path(__file__)),
        "cohort": {k: {"speakers": len(np.unique(u)), "rows": len(u)} for k, u in speakers.items()},
        "means": {k: reference.summarize(v) for k, v in scores.items()},
        "effects": effects,
        "criteria": checks,
        "passes": all(checks.values()),
        "published_default": False,
    }


if __name__ == "__main__":
    write_once(RESULT, report())
