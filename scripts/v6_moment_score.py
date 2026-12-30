import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import v6_deep_voice_score as earlier
from scripts import v6_gated_score as base
from scripts import v6_moment_inference as inference
from scripts import v6_moment_reader as fit
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

ref = base.ref
pool = fit.pool
RULE = fit.PLAN["evidence"]
PRIMARY = RULE["primary"]


def conditions():
    return [
        f"{arm}.{history}" for arm in fit.ARMS for history in fit.CFG["names"]
    ] + RULE["old"]


def comparators():
    return [
        k
        for k in conditions()
        if k != PRIMARY and (k.startswith("ordered.") or k.endswith(".self"))
    ]


def require(panel):
    names = conditions()
    if (
        len(names) != len(set(names))
        or set(panel) != set(names)
        or any(set(d) != set(fit.DOMAINS) for d in panel.values())
    ):
        raise ValueError("Incomplete listener evidence")


def gates(rows):
    rule = RULE["gates"]
    if (
        set(rows) != set(comparators())
        or PRIMARY != "ordered.self"
        or rule["causal_size_claim"]
    ):
        raise ValueError("Different evaluation grid")
    evidence = {k: earlier.supported(v) for k, v in rows.items()}
    source = rows["late.self"]
    wins = sum(source[d]["listener_ce"]["delta"] < 0 for d in fit.DOMAINS)
    point = source["equal_domain"]
    material = bool(point["listener_ce"]["delta"] <= rule["material_vs_late"])
    retained = bool(point["majority_accuracy"]["delta"] >= 0)
    passed = bool(
        material
        and retained
        and wins >= rule["improved_domains_vs_late"]
        and all(evidence[k] for k in rule["upper_ci_below_zero_against"])
    )
    weighting = passed and all(
        evidence[k] for k in rule["weighting_upper_ci_below_zero_after_primary"]
    )
    chronology = weighting and all(
        evidence[k] for k in rule["chronology_upper_ci_below_zero_after_weighting"]
    )
    return {
        "passed": passed,
        "wins": int(wins),
        "material": material,
        "majority_retained": retained,
        "supported": evidence,
        "weighting": weighting,
        "chronology": chronology,
        "causal_size": False,
        "promotion": False,
    }


def controls(parts, record):
    previous = committed(pool.PRED)
    if (
        record["baseline"] != pool.sha(pool.PRED)
        or record["trajectory"] != previous["trajectory"]
    ):
        raise ValueError("Different parent speech records")
    for k, d, z in base.methods(parts, previous):
        if k in RULE["old"]:
            yield k, d, z


def methods(parts, record):
    for arm in fit.ARMS:
        for domain in fit.DOMAINS:
            z = base.load(fit.path_for(arm, domain), record["arrays"][arm][domain])
            for name, values in zip(fit.CFG["names"], z.swapaxes(0, 1), strict=True):
                yield f"{arm}.{name}", domain, values
    yield from controls(parts, record)


def evaluate(by_method, checks, samples, original):
    require(by_method)
    require(checks)
    scores = {key: ref.metrics.summarize(values) for key, values in by_method.items()}
    for name in RULE["old"]:
        if (
            scores[name] != original["scores"][name]
            or checks[name] != original["stress"][name]
        ):
            raise ValueError(f"Prior listener result changed for {name}")
    primary = by_method[PRIMARY]
    contrasts = {
        key: ref.metrics.contrasts(primary, by_method[key], samples)
        for key in comparators()
    }
    return {
        "gate": gates(contrasts),
        "scores": scores,
        "stress": checks,
        "contrasts": contrasts,
    }


def score():
    fit.signature()
    record = committed(fit.PRED)
    parts = fit.prior.src.prior.panel(False)
    if inference.predictions(parts) != record:
        raise ValueError("Failed label-free replay")
    prior = committed(pool.OUT)
    if prior["packet"] != pool.sha(pool.PRED) or prior["reader"] != pool.sha(
        Path("scripts/v6_gated_score.py")
    ):
        raise ValueError("Unverified prior listener result")
    pops, _ = ref.metrics.depth.populations()
    rng = np.random.default_rng(ref.PLAN["seed"])
    samples = {}
    for d in fit.DOMAINS:
        if not np.array_equal(pops[d].actors.astype(str), parts[d]["actors"]):
            raise ValueError("Listener and speaker rows do not match")
        samples[d] = ref.metrics.Resample(pops[d].actors, rng, ref.PLAN["repeats"])
    panels = {"single": {}, "ensemble": {}}
    audits = {mode: {} for mode in panels}
    for k, d, values in methods(parts, record):
        if d in panels["single"].get(k, {}):
            raise ValueError("Two predictions for the same comparison")
        result = base.earlier.reduce_both(d, pops[d], parts[d]["self"], values)
        for mode, (points, checks) in result.items():
            panels[mode].setdefault(k, {})[d] = points
            audits[mode].setdefault(k, {})[d] = checks
    results = {
        mode: evaluate(points, audits[mode], samples, prior[mode])
        for mode, points in panels.items()
    }
    return results | {
        "primary": PRIMARY,
        "exploratory": True,
        "plan": pool.sha(fit.SPEC),
        "reader": pool.sha(Path("scripts/v6_moment_score.py")),
        "packet": pool.sha(fit.PRED),
        "prior": pool.sha(pool.OUT),
        "support": record["trajectory"],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    result = score()
    if args.verify:
        if committed(fit.OUT) != result:
            raise ValueError("Listener result changed")
    else:
        write_once(fit.OUT, result)
    print(result["single"]["gate"], digest(fit.OUT), flush=True)
